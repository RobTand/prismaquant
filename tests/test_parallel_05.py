"""Package 05: batches and concurrent streams of the URTQ1 pool encoder give the bytes of the one-unit serial loop.

The backend is an ABI stand-in, so these tests say nothing about the real search. No test reads a clock: a barrier or an event sets each order."""
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from threading import Barrier, Condition, Event

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from prismaquant import urtq_encode_fast as urtq, urtq_spec
from prismaquant.digests import IncrementalSha256, bytes_sha256hex
from prismaquant.ieee_matmul import ieee_matmul_ctx
from prismaquant.pqx_cache import PqxCache
from prismaquant.pqx_pool import CacheKey
from prismaquant.tensor_digests import tensor_hash_update, token_ids_int32_sha256

RATES = (1, 2.5, 6)
IDENTITY = dict(source_id="src", encoder_version="pqx_ext-encode-v1")


def test_encoder_exposes_the_capture_guard_and_keeps_its_boundaries():
    assert (urtq.COLLAPSE_REL_FROB, urtq.COLLAPSE_ROW_REL_FROB, urtq.COLLAPSE_ROW_MIN_REL_FROB) == (0.5, 2.0, 0.35)
    assert urtq_spec.collapse_reasons(0.5, 2.0, 2) == ()
    assert urtq_spec.collapse_reasons(0.35, 2.1, 2) == ()
    assert urtq_spec.collapse_reasons(0.36, 2.1, 2) == ("max_row_rel_frob",)
    assert urtq_spec.collapse_reasons(0.51, 2.0, 2) == ("rel_frob",)


def thread_map(workers, fn, items):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def reversed_map(fn, items):
    """Start all items together and make each one end after the item that follows it. Return the results in order."""
    items = list(items)
    if not items:
        return []
    start, ended = Barrier(len(items)), [Event() for _ in items]

    def run(i):
        start.wait(60)
        try:
            return fn(items[i])
        finally:
            assert i + 1 == len(items) or ended[i + 1].wait(60)
            ended[i].set()

    with ThreadPoolExecutor(len(items)) as pool:
        futures = [pool.submit(run, i) for i in range(len(items))]
        return [f.result() for f in futures]


class TileBackend:
    """A stand-in with the ``pqx_ext.encode`` ABI. Each result depends on its own tile alone, as in the real search."""
    WORK_PER_TILE = 1024

    def __init__(self):
        self.precisions = set()

    def urtq_codeword_table(self, device):
        return torch.from_numpy(urtq_spec.codeword_table().copy())

    def urtq_trellis_search_workspace_bytes(self, tiles, k2):
        return tiles * self.WORK_PER_TILE

    def urtq_trellis_search(self, x, gain, k2, codes, values, work, *, status):
        assert x.shape == gain.shape == codes.shape == values.shape and work.numel() >= len(x) * self.WORK_PER_TILE
        self.precisions.add(torch.backends.mkldnn.matmul.fp32_precision)
        seed = (x.mul(1024).round().long() + gain.float().mul(64).round().long()).sum(1) & 0x7FFF
        words = (seed[:, None] * 1315423911 + torch.arange(256)[None] * 2654435761) & 0xFFFF
        codes.copy_((words - 32768).to(torch.int16))
        values.copy_(urtq_spec.codeword_values(words).float())

    def urtq_pack(self, windows, k2, out, *, status):
        out.copy_(windows[:, :8 * k2] * 3 + windows.flip(1)[:, :8 * k2])


def _case(seed, n, k):
    """A weight ``[N, K]``, its raw input Gram and an output Fisher diagonal."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(4 * k, k, generator=gen)
    return torch.randn(n, k, generator=gen) * 0.05, x.T @ x, torch.rand(n, generator=gen) + 0.1


def _same(a, b):
    assert a.tensors.keys() == b.tensors.keys() and all(torch.equal(t, b.tensors[k]) for k, t in a.tensors.items())
    assert replace(a, tensors={}) == replace(b, tensors={})


MAPS = {"serial": map, "one": partial(thread_map, 1), "two": partial(thread_map, 2), "all": partial(thread_map, 8),
        "reversed": reversed_map}


@pytest.fixture
def inputs():
    """Seven units of three shapes, not grouped: dead channels, a zero weight, a silent input and a cold expert."""
    shapes = dict(gate0=(32, 48), down0=(48, 32), gate1=(32, 48), q=(16, 64), down1=(48, 32), gate2=(32, 48), gate3=(32, 48))
    cases = {u: _case(50 + i, *shape) for i, (u, shape) in enumerate(shapes.items())}
    cases["gate1"][0].zero_()
    cases["gate2"][1].zero_()
    cases["gate3"][0][:, 5], cases["gate3"][0][9] = 0.0, 0.0
    weights, grams, fishers = ({u: c[i] for u, c in cases.items()} for i in range(3))
    fishers["down1"] = None
    counts = dict.fromkeys(shapes, 192) | dict(gate0=0, down0=40)
    return dict(weights=weights, grams=grams, rates=RATES, fishers=fishers, sample_counts=counts,
                moe_units=tuple(u for u in shapes if u != "q"), encode_rows=torch.tensor([[1, 2, 3]]),
                fit_rows=torch.tensor([[7, 8, 9]]), **IDENTITY)


def serial_pool(ctx, weights, grams, rates, *, sample_counts, encode_rows, fit_rows, source_id, encoder_version, fishers, moe_units):
    """The loop of ``encode_pool`` before the batches (71aa1559), kept as the reference."""
    cal_id, pool = token_ids_int32_sha256([encode_rows]), {}
    for unit, weight in weights.items():
        factor = urtq.factor_gram(grams[unit], sample_counts[unit], is_moe_expert=unit in moe_units)
        p_out, statistics = fishers[unit], IncrementalSha256()
        for t in (grams[unit], torch.tensor([sample_counts[unit]]), *(() if p_out is None else (p_out,))):
            tensor_hash_update(statistics, t)
        price = "p1" if p_out is None else f"fisher_floor{urtq.FISHER_FLOOR_RATIO!r}"
        for rate in rates:
            encoded = urtq.encode_urtq_linear(ctx, weight, factor, rate, p_out=p_out)
            pool[unit, urtq_spec.format_urtq_name(rate)] = CacheKey(
                unit, rate, urtq_spec.CODEBOOK, source_id, cal_id, encoder_version, factor.sigma_reg, 0,
                f"als{urtq.REFIT_PASSES}_b{factor.beta!r}_{price}_{statistics.hexdigest()}", "ieee_fp32",
                quant_format=urtq_spec.QUANT_FORMAT, scale_dtype=encoded.scale_dtype), encoded
    return pool


def _context(backend=None, max_tiles=5):
    return urtq.DeviceEncoderContext("cpu", backend=backend or TileBackend(), max_tiles=max_tiles)


def _payloads(root, pool):
    cache = PqxCache(root)
    for key, encoded in pool.values():
        cache.put_tensors(key, encoded.tensors)
    return {cell: bytes_sha256hex((root / key.path).read_bytes()) for cell, (key, _) in pool.items()}


def _limit(weights, units, ctx=None):
    """The least ``batch_bytes`` that puts ``units`` of the first shape in one batch: the estimate of that batch."""
    ctx = ctx or _context()
    return bisect_left(range(1 << 32), units, key=lambda size: len(next(iter(urtq._pool_batches(ctx, weights, RATES, max(size, 1))))))


@pytest.mark.parametrize("batch", ["one", "two", "all"])
@pytest.mark.parametrize("name", MAPS)
def test_a_pool_has_the_bytes_of_the_serial_loop(tmp_path, inputs, name, batch):
    batch_bytes = dict(one=1, two=_limit(inputs["weights"], 2), all=1 << 30)[batch]
    expected, ctx = serial_pool(_context(), **inputs), _context()
    precision = torch.backends.mkldnn.matmul.fp32_precision
    pool = urtq.encode_pool(ctx, **inputs, batch_bytes=batch_bytes, ordered_map=MAPS[name])
    assert list(pool) == list(expected)  # Pool order, not batch order.
    for cell, (key, encoded) in pool.items():
        assert key == expected[cell][0]
        _same(encoded, expected[cell][1])
    assert _payloads(tmp_path / "new", pool) == _payloads(tmp_path / "old", expected)
    assert ctx.backend.precisions == {"ieee"} and torch.backends.mkldnn.matmul.fp32_precision == precision


def test_batches_hold_one_shape_within_the_byte_limit(inputs):
    weights = inputs["weights"]
    batches = lambda size: list(urtq._pool_batches(_context(), weights, RATES, size))
    assert batches(1) == [["gate0"], ["gate1"], ["gate2"], ["gate3"], ["down0"], ["down1"], ["q"]]
    assert batches(_limit(weights, 2)) == [["gate0", "gate1"], ["gate2", "gate3"], ["down0", "down1"], ["q"]]
    assert batches(1 << 30) == [["gate0", "gate1", "gate2", "gate3"], ["down0", "down1"], ["q"]]


def test_two_threads_of_one_context_never_share_a_workspace():
    """All CPU threads use stream 0. The search of two tiles asks for its buffer while the search of four holds one."""
    entered, meet, seen = Event(), Barrier(2), []

    class Meeting(TileBackend):
        def urtq_trellis_search(self, x, gain, k2, codes, values, work, *, status, **options):
            super().urtq_trellis_search(x, gain, k2, codes, values, work, status=status, **options)
            seen.append((work.data_ptr(), work.numel(), status.data_ptr()))
            entered.set()
            meet.wait(60)

    ctx = _context(Meeting())

    def search(tiles):
        assert tiles == 4 or entered.wait(60)
        status = ctx.new_status()
        x = torch.full((tiles, 256), 0.25)
        return ctx.search(x, torch.ones_like(x), 4, status), status

    one, two = thread_map(2, search, (4, 2))
    (a, n, sa), (b, k, sb) = seen
    assert (a + n <= b or b + k <= a) and sa != sb and {n, k} == {4 * 1024, 2 * 1024}
    assert torch.equal(one[0][1][:2], two[0][1]) and not one[1].any() and not two[1].any()


@pytest.mark.parametrize("name", MAPS)
def test_a_violation_refuses_the_pool_and_stays_in_its_own_status(inputs, name):
    """Only the 16 x 64 unit packs four tiles. Its status word must refuse, and no other batch may report it."""
    statuses = []

    class Overlap(TileBackend):
        def urtq_pack(self, windows, k2, out, *, status=None):
            super().urtq_pack(windows, k2, out, status=status)
            if len(windows) == 4:
                status |= 8
            statuses.append((len(windows), status))

    with pytest.raises(RuntimeError, match="0x8 pack overlap"):
        urtq.encode_pool(_context(Overlap()), **inputs, batch_bytes=1, ordered_map=MAPS[name])
    assert {int(status) for tiles, status in statuses if tiles == 4} == {8}
    assert {int(status) for tiles, status in statuses if tiles != 4} == {0}


@pytest.mark.parametrize("name", MAPS)
@pytest.mark.parametrize("damage", ["gram", "weight", "fisher"])
def test_one_damaged_unit_gives_the_serial_refusal(inputs, name, damage):
    table = dict(gram="grams", weight="weights", fisher="fishers")[damage]
    inputs[table]["gate2"] = inputs[table]["gate2"].clone()
    inputs[table]["gate2"].view(-1)[3] = float("nan")
    with pytest.raises(ValueError) as serial:
        serial_pool(_context(), **inputs)
    with pytest.raises(ValueError) as batched:
        urtq.encode_pool(_context(), **inputs, ordered_map=MAPS[name])
    assert str(batched.value) == str(serial.value)


# ------------------------------------------------------------------------------------------------ refusals of a pool
def _refusal(call):
    with pytest.raises(Exception) as caught:
        call()
    return type(caught.value), str(caught.value)


def _pool(*shapes):
    """The inputs of a pool with units ``u0``, ``u1`` and so on."""
    cases = {f"u{i}": _case(70 + i, *shape) for i, shape in enumerate(shapes)}
    weights, grams, fishers = ({u: c[i] for u, c in cases.items()} for i in range(3))
    return dict(weights=weights, grams=grams, fishers=fishers, rates=(1, 6), sample_counts=dict.fromkeys(cases, 192), moe_units=(),
                encode_rows=torch.tensor([[1, 2, 3]]), fit_rows=torch.tensor([[7, 8, 9]]), **IDENTITY)


@pytest.mark.parametrize("batch_bytes", [1, 1 << 30])
@pytest.mark.parametrize("weight", [None, torch.ones(48), torch.ones(1, 32, 48), torch.ones(0, 0), torch.ones(16, 0), torch.ones(0, 48),
                                    torch.ones(32, 48, dtype=torch.int32), torch.ones(24, 48)],
                         ids=["none", "1d", "3d", "0x0", "16x0", "0x48", "int", "unaligned"])
@pytest.mark.parametrize("name", ["serial", "two", "reversed"])
def test_a_malformed_weight_gives_the_refusal_of_the_serial_loop(name, weight, batch_bytes):
    inputs = _pool((32, 48), (32, 48), (32, 48))
    inputs["weights"]["u1"] = weight
    expected = _refusal(lambda: serial_pool(_context(), **inputs))
    assert issubclass(expected[0], ValueError) and ("invalid URTQ1 encode: " in expected[1] or expected[0] is urtq_spec.UrtqUnalignedShard)
    assert _refusal(lambda: urtq.encode_pool(_context(), **inputs, batch_bytes=batch_bytes, ordered_map=MAPS[name])) == expected


def test_an_empty_gram_and_weight_refuse_in_the_encoder():
    inputs = _pool((32, 48))
    inputs["weights"]["u0"], inputs["grams"]["u0"] = torch.ones(0, 0), torch.ones(0, 0)
    assert _refusal(lambda: urtq.encode_pool(_context(), **inputs)) == (ValueError, "invalid URTQ1 encode: input Gram")


@pytest.mark.parametrize("batch_bytes", [0, -5, True, 1.5, 1e9, None, "1"])
def test_a_batch_limit_is_a_positive_int(inputs, batch_bytes):
    with pytest.raises(ValueError, match="invalid URTQ1 encode: batch_bytes"):
        urtq.encode_pool(_context(), **inputs, batch_bytes=batch_bytes)


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("batch_bytes", [1, 1 << 30])
@pytest.mark.parametrize("name", MAPS)
@pytest.mark.parametrize("shapes, damage, message", [
    (((32, 48), (16, 64), (32, 48)), dict(u1=("weights", NAN), u2=("grams", NAN)), "nonfinite weight"),
    (((16, 48), (32, 48), (16, 48)), dict(u1=("grams", NAN), u2=("weights", NAN)), "input Gram"),
    (((32, 48), (16, 64), (32, 48)), dict(u1=("grams", NAN), u2=("weights", INF)), "input Gram"),
    (((32, 48), (32, 48), (32, 48)), dict(u1=("fishers", NAN), u2=("grams", NAN)), "output Fisher"),
])
def test_the_first_invalid_unit_of_the_pool_refuses(name, shapes, damage, message, batch_bytes):
    """The failing stage of a unit comes before the shape and the batch that hold it."""
    inputs = _pool(*shapes)
    for unit, (table, value) in damage.items():
        inputs[table][unit].view(-1)[3] = value
    expected = _refusal(lambda: serial_pool(_context(), **inputs))
    assert message in expected[1]
    assert _refusal(lambda: urtq.encode_pool(_context(), **inputs, batch_bytes=batch_bytes, ordered_map=MAPS[name])) == expected


def test_no_batch_after_the_first_invalid_unit_is_encoded():
    inputs, sizes = _pool((32, 48), (16, 64), (48, 32)), []
    inputs["grams"]["u0"][3, 3] = NAN

    class Counting(TileBackend):
        def urtq_pack(self, windows, k2, out, *, status):
            sizes.append(len(windows))
            super().urtq_pack(windows, k2, out, status=status)

    with pytest.raises(ValueError, match="input Gram"):
        urtq.encode_pool(_context(Counting()), **inputs)
    assert not sizes


def test_an_error_of_a_whole_batch_stands_if_each_unit_encodes_alone(monkeypatch):
    encode = urtq.encode_urtq_batch

    def small(ctx, weights, *args, **options):
        if len(weights) > 1:
            raise MemoryError("the batch")
        return encode(ctx, weights, *args, **options)

    monkeypatch.setattr(urtq, "encode_urtq_batch", small)
    with pytest.raises(MemoryError, match="the batch"):
        urtq.encode_pool(_context(), **_pool((32, 48), (32, 48)))


def test_a_map_that_loses_a_batch_refuses(inputs):
    with pytest.raises(ValueError, match="the map lost a batch"):
        urtq.encode_pool(_context(), **inputs, ordered_map=lambda fn, items: list(map(fn, items))[:-1])


# ------------------------------------------------------------------------------------------------ matmul precision
MATMUL = torch.backends.mkldnn.matmul, torch.backends.cuda.matmul


@pytest.fixture
def low_precision():
    """The process starts at BF16 on the CPU and TF32 on CUDA. ``read`` gives both values."""
    old = [m.fp32_precision for m in MATMUL]
    MATMUL[0].fp32_precision, MATMUL[1].fp32_precision = "bf16", "tf32"
    yield lambda: tuple(m.fp32_precision for m in MATMUL)
    for m, value in zip(MATMUL, old):
        m.fp32_precision = value


class Held(TileBackend):
    """The first search of ``tiles`` tiles waits for ``release``. ``seen`` has the precision after each search."""
    def __init__(self, tiles=None):
        super().__init__()
        self.tiles, self.entered, self.release, self.seen = tiles, Event(), Event(), []

    def urtq_trellis_search(self, x, gain, k2, codes, values, work, *, status):
        if self.tiles in (None, len(x)) and not self.entered.is_set():
            self.entered.set()
            assert self.release.wait(60)
        super().urtq_trellis_search(x, gain, k2, codes, values, work, status=status)
        self.seen.append(tuple(m.fp32_precision for m in MATMUL))


def test_a_refused_batch_does_not_change_the_precision_of_a_running_one(low_precision):
    """Batch 1 is inside its search when batch 0 refuses. The executor outlives the pool, so nothing else joins batch 1."""
    inputs, backend = _pool((32, 48), (16, 64)), Held()
    inputs["grams"]["u0"][3, 3] = NAN
    check = urtq._check_gram

    def late(gram, where):
        if gram is inputs["grams"]["u0"]:
            assert backend.entered.wait(60)
            backend.release.set()
        check(gram, where)

    with pytest.MonkeyPatch.context() as patch, ThreadPoolExecutor(2) as pool:
        patch.setattr(urtq, "_check_gram", late)
        with pytest.raises(ValueError, match="input Gram"):
            urtq.encode_pool(_context(backend), **inputs, ordered_map=pool.map)
        after = low_precision()
    assert set(backend.seen) == {("ieee", "ieee")} and after == low_precision() == ("bf16", "tf32")


def test_a_pool_waits_for_its_workers_if_the_map_fails(low_precision, monkeypatch):
    """The map gives up while a batch runs. Only the wait of the pool lets that batch go on, so a pool without it fails here."""
    backend, futures, finished = Held(), [], Event()
    encode = urtq.encode_urtq_batch

    def track(*args, **kwargs):
        rows = encode(*args, **kwargs)
        finished.set()
        return rows

    monkeypatch.setattr(urtq, "encode_urtq_batch", track)

    class Turn(Condition):
        def wait_for(self, *args):
            backend.release.set()
            return super().wait_for(*args)

    monkeypatch.setattr(urtq, "Condition", Turn, raising=False)
    with ThreadPoolExecutor(1) as pool:
        def abandon(fn, items):
            futures.extend(pool.submit(fn, item) for item in items)
            assert backend.entered.wait(60)
            raise KeyError("the map")

        try:
            with pytest.raises(KeyError, match="the map"):
                urtq.encode_pool(_context(backend), **_pool((32, 48), (16, 64)), ordered_map=abandon)
            assert finished.is_set() and low_precision() == ("bf16", "tf32")
        finally:
            backend.release.set()
    assert set(backend.seen) == {("ieee", "ieee")} and low_precision() == ("bf16", "tf32")
    assert futures[0].result()
    assert futures[1].result() == {}  # The batch that waited in the queue did not encode.


def test_the_last_of_two_overlapping_pools_restores_the_precision(low_precision):
    """Pool A enters, pool B enters, A leaves, then B searches and leaves."""
    a, b = Held(), Held()
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(urtq.encode_pool, _context(a), **_pool((32, 48)))
        assert a.entered.wait(60)
        second = pool.submit(urtq.encode_pool, _context(b), **_pool((16, 64)))
        assert b.entered.wait(60)
        a.release.set()
        first.result(60)
        between = low_precision()
        b.release.set()
        second.result(60)
    assert between == ("ieee", "ieee") and set(a.seen + b.seen) == {between} and low_precision() == ("bf16", "tf32")


def test_an_overlapping_plain_scope_cannot_change_a_running_pool(low_precision):
    """A plain ``ieee_matmul_ctx`` opens before the pool and closes during it: a second scope spans the last search."""
    backend, other = Held(), ieee_matmul_ctx()
    other.__enter__()
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(urtq.encode_pool, _context(backend), **_pool((32, 48)))
        assert backend.entered.wait(60)
        other.__exit__(None, None, None)
        between = low_precision()
        with ieee_matmul_ctx():
            backend.release.set()
            assert result.result(60)
            assert low_precision() == ("ieee", "ieee")
    assert set(backend.seen) == {between} == {("ieee", "ieee")}
    assert low_precision() == ("bf16", "tf32")


def test_a_pool_refuses_if_other_code_changes_the_precision(low_precision):
    backend = Held()
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(urtq.encode_pool, _context(backend), **_pool((32, 48)))
        assert backend.entered.wait(60)
        MATMUL[0].fp32_precision = "bf16"
        backend.release.set()
        with pytest.raises(RuntimeError, match="precision changed"):
            result.result(60)
    assert low_precision() == ("bf16", "tf32")


# ------------------------------------------------------------------------------------------------------ batch memory
class LiveBytes(TorchDispatchMode):
    """The peak of the live tensor storages that the operations of one thread make."""
    def __init__(self):
        super().__init__()
        self.live, self.peak = {}, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor):
                storage = t.untyped_storage()
                self.live.setdefault(storage._cdata, (StorageWeakRef(storage), storage.nbytes()))
        self.live = {k: v for k, v in self.live.items() if not v[0].expired()}
        self.peak = max(self.peak, sum(size for _, size in self.live.values()))
        return out


class Quiet(TileBackend):
    """A search without tensors of its own, so the peak has only the encoder and the workspace."""
    def urtq_trellis_search(self, x, gain, k2, codes, values, work, *, status):
        codes.zero_()
        values.fill_(1.0)

    def urtq_pack(self, windows, k2, out, *, status):
        out.zero_()


@pytest.mark.parametrize("units", [2, 6])
@pytest.mark.parametrize("shape", [(128, 64), (64, 64), (256, 256), (64, 512), (1024, 128), (2048, 256), (65536, 16)])
def test_the_estimate_covers_the_live_peak_of_a_batch(shape, units):
    """The gain trials hold most bytes of a small unit. The former estimate had a fifth of them or less."""
    inputs, ctx = _pool(*[shape] * units) | dict(rates=RATES), _context(Quiet(), max_tiles=512)
    estimate = _limit(inputs["weights"], units, ctx)
    with LiveBytes() as memory:
        urtq.encode_pool(ctx, **inputs, batch_bytes=estimate)
    print("PEAK", shape, units, memory.peak, estimate, round(estimate / memory.peak, 2))
    assert memory.peak <= estimate <= 3 * memory.peak


def test_a_unit_over_the_limit_encodes_alone():
    """A Linear does not split, so the limit cannot refuse it. Its neighbours of another shape keep their batches."""
    weights = _pool((256, 256), (32, 48), (256, 256), (32, 48))["weights"]
    limit = _limit({u: weights[u] for u in ("u1", "u3")}, 2)
    assert list(urtq._pool_batches(_context(), weights, RATES, limit)) == [["u0"], ["u2"], ["u1", "u3"]]
