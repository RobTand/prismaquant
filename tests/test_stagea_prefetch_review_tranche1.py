"""Review tranche 1 regressions: per-context cancel, no read after cancel.

Covers prefetch-review blockers 1-4 at the seams, against the CURRENT
implementation first (red), then the fix (green):

1. Cancellation isolation: shutting down one StreamingContext must not
   abort another context's staged wait. The production wait honors
   whatever event the implementation threads through; the fake below
   honors the same source (the context's own event when the
   implementation provides one, else the legacy module-global event),
   with per-context semantics for the former (CancelledError, no payload
   read) and legacy semantics for the latter (generic refusal after a
   payload attempt). Either way the assertions are identical.
2. A cancelled wait raises CancelledError promptly; it never resolves as
   a coverage miss and never falls through to payload reading. The owning
   future therefore holds CancelledError, and teardown drains without
   masking the primary capture failure.
3. Entry, landing and cancellation use events. A 30 s bound lets the
   fake read return if neither landing nor cancellation arrives.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor

import pytest
import torch

import prismaquant.streaming_model as streaming_model
from prismaquant.layer_streaming import LayerCache
from prismaquant.streaming_model import StreamingContext

LAYER_BYTES = 1 << 20
BOUND_S = 30.0


def _tensors(L: int):
    return {f"model.layers.{L}.weight": torch.full(
        (LAYER_BYTES // 4,), float(L), dtype=torch.float32)}


def _make_ctx():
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
    ctx_a, ctx_b = _make_ctx(), _make_ctx()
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
    ctx = _make_ctx()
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
