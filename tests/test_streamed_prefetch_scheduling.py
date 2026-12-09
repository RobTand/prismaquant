"""Prefetch scheduling for the sequential streamed layer walk.

Regression cover for the GLM-5.3-Flash loader starvation (2026-08-26): the
probe's phase-1/phase-3 sweeps read 891 GB for a walk that needed ~520 GB,
because a prefetch whose `put()` the dynamic budget refused — or whose
`pinned_until_read` entry a pressure trim evicted — was silently discarded
and re-read synchronously by the consumer.

No GPU and no model: these drive `StreamingContext`'s scheduling logic over
a stub layer reader.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import prismaquant.layer_streaming as layer_streaming
import prismaquant.streaming_model as streaming_model
from prismaquant.layer_streaming import LayerCache
from prismaquant.streaming_model import StreamingContext
import time
from concurrent.futures import CancelledError


LAYER_BYTES = 1 << 20  # 1 MiB of "layer"


def _layer_tensors(L: int) -> dict[str, torch.Tensor]:
    return {
        f"model.layers.{L}.weight": torch.full(
            (LAYER_BYTES // 4,), float(L), dtype=torch.float32,
        )
    }


def _make_ctx(
    monkeypatch,
    *,
    num_layers: int = 8,
    cache_bytes: int = 64 * LAYER_BYTES,
    max_entries: int | None = None,
    workers: int = 4,
    pressure_floor: int = 0,
    reads: list[int] | None = None,
) -> StreamingContext:
    """A StreamingContext whose layer reader is a counted stub."""
    read_log = reads if reads is not None else []

    def fake_read(prefix, *args, **kwargs):
        L = int(prefix.rstrip(".").rsplit(".", 1)[-1])
        read_log.append(L)
        return _layer_tensors(L)

    monkeypatch.setattr(streaming_model, "_read_layer_to_device", fake_read)

    ctx = object.__new__(StreamingContext)
    ctx.layers_prefix = "model.layers."
    ctx.num_layers = num_layers
    ctx.weight_shard = {}
    ctx.weight_ckpt = {}
    ctx.buffer_dtypes = {}
    ctx.device = torch.device("cpu")
    ctx.dtype = torch.float32
    ctx.fp8_scale_inv_map = {}
    ctx.expert_packer = None
    ctx.concat_merger = None
    ctx.source_authentication = None
    ctx.estimated_layer_bytes = LAYER_BYTES
    ctx.prefetch_workers = workers
    ctx.prefetch_min_available_bytes = pressure_floor
    ctx.prefetch_memory_skips = 0
    ctx.prefetch_delivered_unretained = 0
    ctx.prefetch_released_stale = 0
    ctx._inflight = {}
    ctx._inflight_lock = threading.Lock()
    ctx._last_installed = None
    ctx._walk_step = 0
    ctx.layer_cache = LayerCache(max_bytes=cache_bytes, max_entries=max_entries)
    ctx.max_cache_slots = ctx.layer_cache.max_entries
    ctx.prefetch_pool = ThreadPoolExecutor(max_workers=workers)
    ctx._read_log = read_log
    return ctx


def _drain(ctx: StreamingContext) -> None:
    ctx.prefetch_pool.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 1. The bug itself: a refused put must not cost a second read.
def test_refused_put_is_still_delivered_and_never_re_read(monkeypatch):
    reads: list[int] = []
    ctx = _make_ctx(monkeypatch, reads=reads)
    # Budget that admits nothing: exactly the GLM condition, where
    # `_effective_max()` fell below one layer while the walk still needed it.
    monkeypatch.setattr(ctx.layer_cache, "_effective_max", lambda: 0)

    fut = ctx.schedule_prefetch(3)
    assert fut is not None
    fut.result()
    assert not ctx.layer_cache.peek(3), "budget was supposed to refuse the put"

    tensors, src = ctx.ensure_loaded(3)

    assert src == "wait", "a completed prefetch must be delivered, not re-read"
    assert torch.equal(tensors["model.layers.3.weight"][0], torch.tensor(3.0))
    assert reads == [3], f"layer 3 was read {len(reads)} times: {reads}"
    assert ctx.prefetch_delivered_unretained == 1
    _drain(ctx)


def test_pre_fix_lever_reproduces_the_double_read(monkeypatch):
    """`PRISMAQUANT_PREFETCH_DELIVERY=0` must restore the old behaviour, so
    the A/B that measured the fix stays reproducible."""
    monkeypatch.setenv("PRISMAQUANT_PREFETCH_DELIVERY", "0")
    reads: list[int] = []
    ctx = _make_ctx(monkeypatch, reads=reads)
    monkeypatch.setattr(ctx.layer_cache, "_effective_max", lambda: 0)

    ctx.schedule_prefetch(3).result()
    _tensors, src = ctx.ensure_loaded(3)

    assert src == "cold"
    assert reads == [3, 3]
    _drain(ctx)


# ---------------------------------------------------------------------------
# 2. The enqueue itself: a sequential walk keeps the window in flight.
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_sequential_walk_keeps_the_lookahead_window_enqueued(
    monkeypatch, direction,
):
    reads: list[int] = []
    ctx = _make_ctx(monkeypatch, num_layers=8, reads=reads)
    order = range(8) if direction == "forward" else range(7, -1, -1)

    seen_inflight = []
    srcs = []
    for L in order:
        tensors, src = ctx.ensure_loaded(L)
        srcs.append(src)
        # `install()` normally drives this; there is no live model here.
        ctx._top_up_prefetch(L)
        with ctx._inflight_lock:
            seen_inflight.append(sorted(ctx._inflight))
        del tensors

    # Layer 0 of the walk cannot be prefetched (nothing has run yet), and the
    # second layer only gets a window once the stride is known. Everything
    # after that must be served without touching the cold loader.
    assert srcs[0] == "cold"
    assert "cold" not in srcs[2:], f"cold reads mid-walk: {srcs}"
    assert any(seen_inflight[2:]), "lookahead window never got enqueued"
    assert len(reads) == len(set(reads)) == 8, f"re-read layers: {reads}"
    _drain(ctx)


def test_random_access_walk_does_not_speculate(monkeypatch):
    """Polish flips and isolated re-runs jump around; extrapolating a
    direction from them would prefetch layers nobody asked for."""
    reads: list[int] = []
    ctx = _make_ctx(monkeypatch, num_layers=16, reads=reads)
    for L in (0, 7, 2, 11):
        ctx.ensure_loaded(L)
        ctx._top_up_prefetch(L)
    _drain(ctx)
    assert sorted(set(reads)) == [0, 2, 7, 11]


# ---------------------------------------------------------------------------
# 3. Admission: unfinished reads are bounded by real memory, not by the static
#    cache budget; completed delivery aliases are already charged there.
def test_admission_bound_limits_unclaimed_prefetches(monkeypatch):
    ctx = _make_ctx(monkeypatch, num_layers=32)
    # Room for two layer-sized speculative reads.
    monkeypatch.setattr(ctx, "affordable_prefetch_slots", lambda: 2)
    block = threading.Event()

    def blocking_read(prefix, *args, **kwargs):
        block.wait(5)
        L = int(prefix.rstrip(".").rsplit(".", 1)[-1])
        return _layer_tensors(L)

    monkeypatch.setattr(streaming_model, "_read_layer_to_device", blocking_read)
    for L in range(8):
        ctx.schedule_prefetch(L)
    with ctx._inflight_lock:
        assert len(ctx._inflight) == 2
    assert ctx.prefetch_memory_skips == 6
    block.set()
    _drain(ctx)


def test_admission_reserves_pending_reads_not_completed_cache_aliases(monkeypatch):
    """Completed opening futures remain claimable aliases, not new reads.

    Their tensors are already charged to MemAvailable and retained in the
    LayerCache. They must not consume the additional-read budget, while queued
    or running futures still consume exactly one reservation each.
    """
    ctx = _make_ctx(monkeypatch, num_layers=8)
    monkeypatch.setattr(ctx, "affordable_prefetch_slots", lambda: 2)

    for L in (0, 1):
        fut = ctx.schedule_prefetch(L)
        assert fut is not None
        fut.result()
        assert ctx.layer_cache.peek(L)
    with ctx._inflight_lock:
        assert set(ctx._inflight) == {0, 1}
        assert all(fut.done() for fut in ctx._inflight.values())

    block = threading.Event()

    def blocking_read(prefix, *args, **kwargs):
        block.wait(5)
        L = int(prefix.rstrip(".").rsplit(".", 1)[-1])
        return _layer_tensors(L)

    monkeypatch.setattr(streaming_model, "_read_layer_to_device", blocking_read)
    assert ctx.schedule_prefetch(2) is not None
    assert ctx.schedule_prefetch(3) is not None
    assert ctx.schedule_prefetch(4) is None

    with ctx._inflight_lock:
        assert set(ctx._inflight) == {0, 1, 2, 3}
        assert sum(not fut.done() for fut in ctx._inflight.values()) == 2
    assert ctx.prefetch_memory_skips == 1
    block.set()
    _drain(ctx)


def test_lookahead_is_clamped_by_affordable_memory(monkeypatch):
    ctx = _make_ctx(monkeypatch, cache_bytes=64 * LAYER_BYTES)
    monkeypatch.setattr(ctx, "affordable_prefetch_slots", lambda: 0)
    # Static budget alone would say 63; memory says one layer at a time.
    assert ctx.suggest_prefetch_lookahead() == 1
    monkeypatch.setattr(ctx, "affordable_prefetch_slots", lambda: 4)
    assert ctx.suggest_prefetch_lookahead() == 4
    _drain(ctx)


def test_turnaround_releases_stale_prefetch_bytes(monkeypatch):
    """Phase-1 forward -> phase-3 reverse: futures now hold layer bytes until
    claimed, so the turnaround has to hand back what it queued ahead."""
    ctx = _make_ctx(monkeypatch, num_layers=8)
    for L in (5, 6, 7):
        ctx.schedule_prefetch(L)
    for fut in list(ctx._inflight.values()):
        fut.result()
    assert len(ctx._inflight) == 3

    # Walk arrives at 4 heading down.
    ctx._last_installed = 5
    ctx._walk_step = -1
    ctx._top_up_prefetch(4)

    with ctx._inflight_lock:
        assert 6 not in ctx._inflight and 7 not in ctx._inflight
    assert ctx.prefetch_released_stale >= 2
    _drain(ctx)


def test_repeated_endpoint_preserves_seeded_reverse_prefetch(monkeypatch):
    """Forward N-1 -> reverse N-1 must not discard the reverse seed.

    The probe installs the top layer at the end of phase 1, prefetches N-2,
    then installs the same top layer to begin phase 3.  A zero delta is a
    phase boundary, not evidence that the old +1 direction should continue.
    """
    reads: list[int] = []
    ctx = _make_ctx(monkeypatch, num_layers=8, reads=reads)
    # Keep the completed future as the only delivery path.  If top-up drops
    # it, ensure_loaded must perform a second source read and the test catches
    # the exact NFS amplification seen by the production schedule.
    monkeypatch.setattr(ctx.layer_cache, "_effective_max", lambda: 0)
    ctx._last_installed = 7
    ctx._walk_step = 1

    reverse_seed = ctx.schedule_prefetch(6)
    assert reverse_seed is not None
    reverse_seed.result()
    assert not ctx.layer_cache.peek(6)

    ctx._top_up_prefetch(7)
    _tensors, src = ctx.ensure_loaded(6)

    assert src == "wait"
    assert reads == [6]
    _drain(ctx)


# ---------------------------------------------------------------------------
# 4. Pressure trim must not evict a layer the walk pinned for imminent use.
def test_pressure_trim_prefers_unpinned_victims(monkeypatch):
    cache = LayerCache(max_bytes=64 * LAYER_BYTES)
    cache.put(0, _layer_tensors(0))                     # cold, unpinned
    cache.put(1, _layer_tensors(1), pinned_until_read=True)

    # One layer short of the floor on entry; the trim's post-eviction
    # re-check then sees the pressure relieved, as it would on a real box.
    calls = {"n": 0}

    def _available():
        calls["n"] += 1
        return 0 if calls["n"] == 1 else 2 * LAYER_BYTES

    monkeypatch.setattr(layer_streaming, "mem_available_bytes", _available)
    cache._pressure_threshold_bytes = LAYER_BYTES  # need one layer freed
    cache._maybe_pressure_shrink()

    assert not cache.peek(0), "unpinned LRU entry should have been the victim"
    assert cache.peek(1), "prefetched-but-unread layer was evicted first"
    assert cache.evicted_pinned == 0


def test_pressure_trim_clears_the_pin_when_it_does_evict(monkeypatch):
    cache = LayerCache(max_bytes=64 * LAYER_BYTES)
    cache.put(0, _layer_tensors(0), pinned_until_read=True)

    monkeypatch.setattr(layer_streaming, "mem_available_bytes", lambda: 0)
    cache._pressure_threshold_bytes = LAYER_BYTES
    cache._maybe_pressure_shrink()

    assert not cache.peek(0)
    assert 0 not in cache._pinned_until_read, "stale pin leaked"
    assert cache.evicted_pinned == 1


# ---------------------------------------------------------------------------
# 5. A read the context already holds is handed back before any admission
#    gate. A consumer re-asserting its schedule under pressure must receive
#    the future it owns, not a refusal counted as a memory skip (#403).
def test_in_flight_read_is_returned_before_the_pressure_gate(monkeypatch):
    ctx = _make_ctx(monkeypatch, num_layers=8)
    started, block = threading.Event(), threading.Event()

    def blocking_read(prefix, *args, **kwargs):
        started.set()
        block.wait(5)
        L = int(prefix.rstrip(".").rsplit(".", 1)[-1])
        return _layer_tensors(L)

    monkeypatch.setattr(streaming_model, "_read_layer_to_device", blocking_read)
    fut = ctx.schedule_prefetch(3)
    assert fut is not None and started.wait(5) and not fut.done()
    ctx.prefetch_min_available_bytes = 1 << 62  # all of MemAvailable is below the floor
    assert ctx.schedule_prefetch(3) is fut
    assert ctx.prefetch_memory_skips == 0
    assert ctx.schedule_prefetch(4) is None
    assert ctx.prefetch_memory_skips == 1
    block.set()
    _drain(ctx)


# Moved from test_stagea_prefetch_review_tranche1 (PQ #6031).
# Review tranche 1 regressions: per-context cancel, no read after cancel.
#
# Covers prefetch-review blockers 1-4 at the seams, against the CURRENT
# implementation first (red), then the fix (green):
#
# 1. Cancellation isolation: shutting down one StreamingContext must not
#    abort another context's staged wait. The production wait honors
#    whatever event the implementation threads through; the fake below
#    honors the same source (the context's own event when the
#    implementation provides one, else the legacy module-global event),
#    with per-context semantics for the former (CancelledError, no payload
#    read) and legacy semantics for the latter (generic refusal after a
#    payload attempt). Either way the assertions are identical.
# 2. A cancelled wait raises CancelledError promptly; it never resolves as
#    a coverage miss and never falls through to payload reading. The owning
#    future therefore holds CancelledError, and teardown drains without
#    masking the primary capture failure.
# 3. Entry, landing and cancellation use events. A 30 s bound lets the
#    fake read return if neither landing nor cancellation arrives.
BOUND_S = 30.0


def _tensors(L: int):
    return {f"model.layers.{L}.weight": torch.full(
        (LAYER_BYTES // 4,), float(L), dtype=torch.float32)}


def _make_review_ctx():
    ctx = object.__new__(StreamingContext)
    ctx.layers_prefix = "model.layers."
    ctx.num_layers = 8
    ctx.weight_shard = {}
    ctx.weight_ckpt = {}
    ctx.buffer_dtypes = {}
    ctx.device = torch.device("cpu")
    ctx.dtype = torch.float32
    ctx.fp8_scale_inv_map = {}
    ctx.expert_packer = None
    ctx.concat_merger = None
    ctx.source_authentication = None
    ctx.estimated_layer_bytes = LAYER_BYTES
    ctx.prefetch_workers = 1
    ctx.prefetch_min_available_bytes = 0
    ctx.prefetch_memory_skips = 0
    ctx.prefetch_delivered_unretained = 0
    ctx.prefetch_released_stale = 0
    ctx._inflight = {}
    ctx._inflight_lock = threading.Lock()
    ctx._last_installed = None
    ctx._walk_step = 0
    # Mirrors production __init__: each context owns its wait-cancellation
    # event. Implementations predating per-context ownership ignore it.
    ctx._staged_wait_cancel = threading.Event()
    ctx.layer_cache = LayerCache(max_bytes=64 * LAYER_BYTES, max_entries=None)
    ctx.max_cache_slots = ctx.layer_cache.max_entries
    ctx.prefetch_pool = ThreadPoolExecutor(max_workers=1)
    return ctx


def _blocking_reader(monkeypatch, ctx, entered, landed, L_wanted):
    """A staged-wait-shaped read honoring the implementation's event source.

    Mirrors production on both sides of the revision: when the legacy
    module-global event exists and fires, the read behaves the legacy way
    (a payload attempt that refuses generically); when the context's own
    event fires, the cancelled owner reads no payload and raises
    CancelledError. A hard production-shaped bound always applies, and
    landing always serves, so no path blocks the suite's teardown.
    """
    from prismaquant import layer_streaming as ls

    ready = threading.Event()
    own = getattr(ctx, "_staged_wait_cancel", None)
    legacy = getattr(ls, "_STAGED_WAIT_CANCEL", None)
    events = tuple(event for event in (landed, own, legacy) if event is not None)

    def notify_after(set_event):
        def notify():
            set_event()
            ready.set()
        return notify

    for event in events:
        monkeypatch.setattr(event, "set", notify_after(event.set))

    def reader(prefix, *args, **kwargs):
        L = int(prefix.rstrip(".").rsplit(".", 1)[-1])
        assert L == L_wanted
        entered.set()
        if not any(event.is_set() for event in events):
            ready.wait(BOUND_S)
        if landed.is_set():
            return _tensors(L)
        if own is not None and own.is_set():
            raise CancelledError(f"layer {L} staged wait cancelled")
        from prismaquant.staged_tier_policy import refuse_pool_bulk_read
        raise refuse_pool_bulk_read(prefix, "readset-not-staged")

    return reader


def test_context_shutdown_does_not_abort_other_context(monkeypatch):
    entered_a, entered_b = threading.Event(), threading.Event()
    landed_a, landed_b = threading.Event(), threading.Event()
    ctx_a, ctx_b = _make_review_ctx(), _make_review_ctx()
    # Rebind the module's reader after A enters its wait.
    monkeypatch.setattr(
        streaming_model, "_read_layer_to_device",
        _blocking_reader(monkeypatch, ctx_a, entered_a, landed_a, 1))
    fut_a = ctx_a.schedule_prefetch(1)
    assert fut_a is not None
    assert entered_a.wait(timeout=10.0), "context A worker never started"
    monkeypatch.setattr(
        streaming_model, "_read_layer_to_device",
        _blocking_reader(monkeypatch, ctx_b, entered_b, landed_b, 2))
    fut_b = ctx_b.schedule_prefetch(2)
    assert fut_b is not None
    assert entered_b.wait(timeout=10.0), "context B worker never started"

    try:
        began = time.monotonic()
        ctx_a.shutdown()
        elapsed_a = time.monotonic() - began
        assert elapsed_a < 10.0, f"A shutdown took {elapsed_a:.1f}s of 30s bound"
        with pytest.raises(CancelledError):
            fut_a.result()
        with ctx_a._inflight_lock:
            assert ctx_a._inflight == {}
        assert ctx_a.prefetch_pool._shutdown
        # The live coexisting context is untouched by A's teardown.
        assert not fut_b.done(), "shutting down A aborted B's staged wait"
        landed_b.set()
        tensors, src = ctx_b.ensure_loaded(2)
        assert torch.equal(tensors["model.layers.2.weight"][0], torch.tensor(2.0))
        assert src in ("hot", "wait")
    finally:
        # Bound teardown on every path: idle pool threads are non-daemon
        # and would hold the pytest worker past the suite otherwise.
        landed_a.set()
        landed_b.set()
        ctx_a.shutdown()
        ctx_b.shutdown()
    with ctx_b._inflight_lock:
        assert ctx_b._inflight == {}
    assert ctx_b.prefetch_pool._shutdown


def test_shutdown_does_not_mask_primary_capture_failure(monkeypatch):
    entered, landed = threading.Event(), threading.Event()
    ctx = _make_review_ctx()
    monkeypatch.setattr(
        streaming_model, "_read_layer_to_device",
        _blocking_reader(monkeypatch, ctx, entered, landed, 1))
    fut = ctx.schedule_prefetch(1)
    assert fut is not None
    assert entered.wait(timeout=10.0), "worker never started"
    with pytest.raises(RuntimeError, match="primary"):
        try:
            raise RuntimeError("primary capture failure")
        finally:
            ctx.shutdown()
    landed.set()


# Moved from test_stagea_speculative_availability_retry (PQ #6031).
# A failed speculative prefetch does not retry on demand.
#
# Production-shaped: drive StreamingContext scheduling over a stub layer
# reader. Integrity and unknown failures fail at once on demand: no retry,
# no pool read, no swallow.
def _retry_tensors(L: int):
    return {f"model.layers.{L}.weight": torch.full((LAYER_BYTES // 4,), float(L), dtype=torch.float32)}


def _make_retry_ctx(monkeypatch, reader):
    monkeypatch.setattr(streaming_model, "_read_layer_to_device", reader)
    monkeypatch.setattr(streaming_model, "mem_available_bytes", lambda: 64 * LAYER_BYTES)
    ctx = object.__new__(StreamingContext)
    ctx.layers_prefix = "model.layers."
    ctx.num_layers = 8
    ctx.weight_shard = {}
    ctx.weight_ckpt = {}
    ctx.buffer_dtypes = {}
    ctx.device = torch.device("cpu")
    ctx.dtype = torch.float32
    ctx.fp8_scale_inv_map = {}
    ctx.expert_packer = None
    ctx.concat_merger = None
    ctx.source_authentication = None
    ctx.estimated_layer_bytes = LAYER_BYTES
    ctx.prefetch_workers = 2
    ctx.prefetch_min_available_bytes = 0
    ctx.prefetch_memory_skips = 0
    ctx.prefetch_delivered_unretained = 0
    ctx.prefetch_released_stale = 0
    ctx._inflight = {}
    ctx._inflight_lock = threading.Lock()
    ctx.layer_cache = LayerCache(max_bytes=64 * LAYER_BYTES)
    ctx.max_cache_slots = ctx.layer_cache.max_entries
    ctx.prefetch_pool = ThreadPoolExecutor(max_workers=2)
    return ctx


def test_speculative_integrity_failure_is_preserved(monkeypatch):
    """Integrity still fails at once: no retry, no swallow, no pool read."""
    from prismaquant.staged_lease import LeaseRefused
    reads: list[int] = []

    def reader(prefix, *args, **kwargs):
        L = int(prefix.rstrip(".").rsplit(".", 1)[-1])
        reads.append(L)
        raise LeaseRefused("lease-open-size-changed", kind="integrity")

    ctx = _make_retry_ctx(monkeypatch, reader)
    try:
        fut = ctx.schedule_prefetch(3)
        assert fut is not None
        with pytest.raises(Exception):
            fut.result()
        with pytest.raises(LeaseRefused):
            ctx.ensure_loaded(3)
        # No retry on integrity: speculation only, never a second read.
        assert reads == [3], f"integrity must not retry, got {reads}"
    finally:
        ctx.shutdown()


def test_unknown_error_with_availability_words_is_not_retried(monkeypatch):
    """Incidental wording is not proof of a transient declared-range cause."""
    reads: list[int] = []

    def reader(prefix, *args, **kwargs):
        L = int(prefix.rstrip(".").rsplit(".", 1)[-1])
        reads.append(L)
        if len(reads) == 1:
            # Corrupt fixture whose message happens to contain availability
            # words: no typed cause, so demand must refuse, not retry.
            raise RuntimeError(
                "stage unpublished then file-missing at readset-not-staged")
        return _retry_tensors(L)

    ctx = _make_retry_ctx(monkeypatch, reader)
    try:
        fut = ctx.schedule_prefetch(3)
        assert fut is not None
        with pytest.raises(Exception):
            fut.result()
        with pytest.raises(RuntimeError, match="file-missing"):
            ctx.ensure_loaded(3)
        assert reads == [3], f"unknown failure must not retry, got {reads}"
    finally:
        ctx.shutdown()


def test_successful_prefetch_served_with_single_read(monkeypatch):
    """Already-queued success delivery is untouched by retry logic."""
    reads: list[int] = []

    def reader(prefix, *args, **kwargs):
        L = int(prefix.rstrip(".").rsplit(".", 1)[-1])
        reads.append(L)
        return _retry_tensors(L)

    ctx = _make_retry_ctx(monkeypatch, reader)
    try:
        fut = ctx.schedule_prefetch(3)
        assert fut is not None
        fut.result()
        tensors, src = ctx.ensure_loaded(3)
        assert torch.equal(tensors["model.layers.3.weight"][0], torch.tensor(3.0))
        assert src in ("hot", "wait")
        assert reads == [3], f"success must cost one read, got {reads}"
    finally:
        ctx.shutdown()


def test_settle_fails_closed_on_failed_future(monkeypatch):
    """Certification never retries, cold-reads, or ignores a failed future."""
    from prismaquant.staged_lease import LeaseRefused
    reads: list[int] = []

    def reader(prefix, *args, **kwargs):
        L = int(prefix.rstrip(".").rsplit(".", 1)[-1])
        reads.append(L)
        raise LeaseRefused("lease-open-size-changed", kind="integrity")

    ctx = _make_retry_ctx(monkeypatch, reader)
    try:
        fut = ctx.schedule_prefetch(3)
        assert fut is not None
        with pytest.raises(Exception):
            fut.result()
        with pytest.raises(LeaseRefused):
            ctx.settle_prefetched_layers([3])
        assert reads == [3], f"settle must add no read, got {reads}"
    finally:
        ctx.shutdown()


def test_snapshot_never_waits_nor_loads(monkeypatch):
    """Inspection describes a pending future without touching it.

    The read blocks until the test releases it, after the snapshot. A read
    that slept instead held teardown for its whole sleep: ``shutdown`` joins
    a read already in progress (PQ #1066). The release wait stays bounded,
    so a snapshot that waits on the future fails the elapsed assertion
    instead of hanging.
    """
    entered = threading.Event()
    release = threading.Event()

    def reader(prefix, *args, **kwargs):
        entered.set()
        release.wait(timeout=30.0)
        return _retry_tensors(3)

    ctx = _make_retry_ctx(monkeypatch, reader)
    ctx.layers = [torch.nn.Linear(4, 4) for _ in range(8)]
    try:
        fut = ctx.schedule_prefetch(3)
        assert fut is not None
        assert entered.wait(timeout=10.0), "worker never started"
        began = time.monotonic()
        snapshot = ctx.source_residency_snapshot([3])
        elapsed = time.monotonic() - began
        assert elapsed < 10.0, f"snapshot waited {elapsed:.1f}s on a pending future"
        states = [o.get("state") for o in snapshot["owners"]
                  if o.get("owner") == "prefetch_future"]
        assert states == ["pending"], f"expected one pending future, got {states}"
        fut.cancel()
    finally:
        release.set()
        ctx.shutdown()
