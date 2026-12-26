"""Bounded double-buffered async prefetcher with strict cancellation and join semantics."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, wait


class AsyncDoubleBufferedPrefetcher:
    """Reads that run ahead of one consumer, at most ``slots`` unconsumed at a time.

    ``ahead(key, fn)`` starts ``fn()`` through ``submit`` while the consumer computes; a repeat for a key
    that already reads ahead is the same read. ``take(key)`` joins and returns it. A read ahead of a full
    window refuses: the consumer would hold more than ``slots`` buffers. ``discard`` frees a slot only after
    its read has ended, and drops the result at once. ``close`` cancels the reads that never started and
    joins the rest, so no read outlives the buffers it fills; it waits for nothing else on a shared pool.
    """

    def __init__(self, submit: Callable[..., Future], slots: int = 2):
        if type(slots) is not int or slots < 1:
            raise ValueError("a prefetcher needs at least one slot")
        self.submit, self.slots = submit, slots
        self.pending: dict[object, Future] = {}

    def ahead(self, key, fn, *args):
        if key in self.pending:
            return
        if len(self.pending) >= self.slots:
            raise RuntimeError(f"prefetch window is full: {self.slots} reads wait for the consumer")
        self.pending[key] = self.submit(fn, *args)

    def __contains__(self, key):
        return key in self.pending

    def take(self, key):
        """Join the read that ran ahead for ``key`` and return its result."""
        return self.pending.pop(key).result()

    def _wait(self, reads):
        return wait(reads)

    def discard(self, key):
        """Drop the read for ``key``: cancel it, or wait for it to end, and release its result."""
        if read := self.pending.get(key):
            if not read.cancel():
                self._wait([read])
            del self.pending[key]

    def close(self):
        running = [read for read in self.pending.values() if not read.cancel()]
        self.pending.clear()
        self._wait(running)
