"""Package 05: batches and concurrent streams of the URTQ1 pool encoder give the bytes of the one-unit serial loop.

The backend is an ABI stand-in, so these tests say nothing about the real search. No test reads a clock: a barrier or an event sets each order."""
from dataclasses import replace
from functools import partial
from threading import Barrier

import pytest
import torch

from prismaquant import urtq_encode_fast as urtq, urtq_spec
from prismaquant.digests import IncrementalSha256, bytes_sha256hex
from prismaquant.pqx_cache import PqxCache
from prismaquant.pqx_pool import CacheKey
from prismaquant.tensor_digests import tensor_hash_update, token_ids_int32_sha256
from tests.parallel_fixtures import TileBackend, reversed_map, thread_map

RATES = (1, 2.5, 6)
IDENTITY = dict(source_id="src", encoder_version="pqx_ext-encode-v1")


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


@pytest.mark.parametrize("batch_bytes", [1, 200_000, 1 << 30])
@pytest.mark.parametrize("name", MAPS)
def test_a_pool_has_the_bytes_of_the_serial_loop(tmp_path, inputs, name, batch_bytes):
    """200,000 bytes hold two of the 32 x 48 units, so that shape takes two batches."""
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
    batches = lambda size: list(urtq._pool_batches(weights, size))
    assert batches(1) == [["gate0"], ["gate1"], ["gate2"], ["gate3"], ["down0"], ["down1"], ["q"]]
    assert batches(200_000) == [["gate0", "gate1"], ["gate2", "gate3"], ["down0", "down1"], ["q"]]
    assert batches(1 << 30) == [["gate0", "gate1", "gate2", "gate3"], ["down0", "down1"], ["q"]]


def test_two_threads_of_one_context_never_share_a_workspace():
    """All CPU threads use stream 0. The two searches overlap in time here, so one buffer for both would be a data race."""
    meet, seen = Barrier(2), []

    class Meeting(TileBackend):
        def urtq_trellis_search(self, x, gain, k2, codes, values, work, *, status, **options):
            super().urtq_trellis_search(x, gain, k2, codes, values, work, status=status, **options)
            seen.append((work.data_ptr(), work.numel(), status.data_ptr()))
            meet.wait(60)

    ctx = _context(Meeting())

    def search(tiles):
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
