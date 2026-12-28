"""One engine moves bytes from a tier to a consumer (PQ #1294, #1291).

The repo grew one hand-rolled loader per stage, each with its own worker
count, depth constant and verification, and most of them ran load and compute
in turn. ``tests/test_io_site_freeze.py`` freezes those sites; new byte
movement goes through this module. It has two layers for reads, and at its end
the bounded maps and the background writer for work that is not a read stream.

**One file, read once.** :func:`load_file` is the read every ProductionWeight
Cache shard takes (moved here from ``production_weight_cache``): the tier
comes from the immutable staged manifest (``residency_map.residency_resolver``
and ``staged_lease``). The staged copy is read under its descriptor window,
the bytes are hashed once and held to the extent's digest, and the
caller's decoder turns them into a value. A staged copy that fails any fence
falls back to the declared file unless the allowed-tier policy is active, in
which case the read refuses. :func:`pin_group` pins a set of staged files under
one reader lease, which is how a window's renders were already pinned
(PQ #1210).

**An ordered stream, read ahead.** :func:`read_stream` takes an ordered stream
of :class:`ReadEntry` and a :class:`budget <ReadBudget>`, and reads entries
ahead of the consumer on this module's one thread pool. The caller never
states a depth or a worker count:

* **Depth** is the budget's live headroom. The engine admits the next entry
  only while its serialized buffer plus its decoded bytes fit the headroom the
  budget reads now, less what is already in flight, so how far it runs ahead is
  whatever the row's memory allows at that moment. Stage B's budget reads its
  capture guard (``CaptureMemoryGuard.headroom_bytes``): cgroup committed bytes
  plus the CUDA reservation, against the row's caps and host floor, less the
  reservation of the phase the consumer is in. Serialized buffers in flight are
  also held to ``budget.buffer_bytes``, the load buffer the plan sealed.
* **Owned bytes.** A stream's reads land in memfds the engine owns
  (:class:`SealedBuffer`), hashed on the pass that reads them and sealed
  against writes before a decoder sees them. A decoder maps the memfd rather
  than copying it, so the decoded value holds exactly the file's pages, and
  dropping the value returns them to the cgroup. A copy into a ``torch``
  CPU tensor would not return them on this platform (see
  :class:`SealedBuffer`), and the depth and the reclaim below both depend on
  freed bytes leaving the reading.
* **Release, not take.** A taken group's bytes stay charged to the budget
  until the consumer calls ``ReadStream.release`` (or takes the next group):
  the consumer holds the values until then, and on unified memory a stream
  that counted them free at the take would read past the row's memory.
* **Reclaim.** An entry read ahead is reclaimable until the consumer demands it.
  ``ReadStream.reclaim`` drops the farthest-ahead ones first, and a budget
  that can refuse (the capture guard) calls it before it would refuse, so a
  read-ahead never fails a check the row would otherwise pass. A dropped entry
  is read again when the budget has room or the consumer asks for it.
* **Workers** follow the measured rates. Each read's own seconds give the
  per-stream rate; the consumer's seconds per group give the time the next
  group has. The engine runs as many reads at once as it needs to land the
  next group within the consumer's shortest measured group, and its whole
  width while the consumer waits or before it has measured anything. The pool
  is sized by the CPU affinity. A stream holds one core back for its
  consumer only while the consumer's measured work (take to take) exceeds its
  measured wait in ``take`` after the first, and before it has measured a work interval
  (``ReadStream._width``, PQ #1533).
* **Order and verification.** A group is delivered only when every one of its
  entries is read, hashed, held to its digest and decoded; entries come back
  in stream order. The first failure in a taken group raises
  :class:`EntryError` at the consumer, naming the entry. A failure while the
  group was only read ahead is normally not final: the group is read again
  when the consumer asks for it, and that read decides. A reader or staging
  gate may instead raise :class:`TerminalReadError` for an irrecoverable
  failure: the failed entry is retained and is never retried, even if the
  consumer had not demanded it yet.
* **Staging.** A group's entries are read only after its ``ready`` callable
  says they are staged, and the group's files are pinned under one lease for
  the reads and released after them. A group that is not ready yet waits until
  the consumer asks for it.

**Range entries** (PQ #1348). An entry with a ``reader`` is not a file: the
stream calls ``reader()`` on a pool thread and delivers what it returns.
Stage B's spill replay reads its chunks this way, byte ranges of its own
job-local scratch file into a buffer the reader allocates. A range entry has
no path, so it is neither staged nor pinned, and no serialized buffer, so it
is charged its held bytes only. It carries no digest, and the stream checks
none: whatever holds its bytes to what was written is the reader's. The
spill verifies each operand's xxh3_64 and raises :class:`TerminalReadError`
on a mismatch, in addition to checking the read's length and grid. Depth, workers,
order, reclaim and the consumer's waits are the stream's, as for a file.

Every consumer wait is timed; ``ReadStream.counters`` is the record the caller
writes to its counters (Stage B: ``counters.json``'s ``io_engine`` block).
"""
from __future__ import annotations

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait as wait_futures
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass
import errno
try:
    import fcntl
except ImportError:
    fcntl = None
from functools import partial
from itertools import islice
import logging
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import threading
import time
from typing import Any, Callable, Hashable, Iterable, Protocol

from .io_buffers import (  # noqa: F401 -- existing engine imports share the leaf implementation
    SealedBuffer, kernel_seal_bits, _F_ADD_SEALS, _F_GET_SEALS, _SEALS,
)
from .io_buffers import copy_extent
from .digests import bytes_sha256hex
from .file_identity import file_stat_signature as _stat_signature
from .residency_map import StagedReadRefused


class TerminalReadError(RuntimeError):
    """An irrecoverable entry failure, retained without retry before demand.

    The engine preserves the diagnostic but drops the original traceback:
    a failed reader's scratch buffer must not stay held outside its budget.
    """


class EntryError(RuntimeError):
    """One stream entry failed; ``key`` names it."""

    def __init__(self, key, cause: BaseException):
        super().__init__(f"io entry {key!r}: {type(cause).__name__}: {cause}")
        self.key = key


# --------------------------------------------------------------------------
# One file, read once
# --------------------------------------------------------------------------

def _close_sealed(raw) -> None:
    if isinstance(raw, SealedBuffer):
        raw.close()


def read_file(path: Path, limit: int, *, declared_signature=None, staged=None,
              lease=None, timing: dict | None = None, sealed: bool = False):
    """Read one declared file's bytes once: ``(raw, receipt, signature)``.

    ``raw`` is ``bytes``, or with ``sealed`` a :class:`SealedBuffer` the
    caller closes.

    ``path`` is always the declared file. A staged read opens the resolver's
    immutable object, and every fence that belongs to the declared object
    still runs on the declared object: the caller's stat signature
    (``declared_signature``) and the receipt's path. The staged object gets
    its own open/read fences plus the digest the manifest published, and a
    failure of any of those raises; :func:`load_file` then refuses.

    Native staged entries use an owned descriptor window: ``lease`` from
    :func:`pin_group`, as ``(lease window, key, staged entry)``, when supplied,
    otherwise one window per read. The reader authenticates object bounds,
    descriptor identity and bytes before returning. The resolver records
    serving identity at the actual open. External cache pins or retained
    phase ownership protect the object's lifetime.

    ``timing``, when given, receives ``read_s``: the seconds spent opening and
    reading the bytes, without the hash, so a caller can measure its
    per-stream rate.
    """
    if staged is not None:
        from .staged_whole_file import read_staged_entry
        if declared_signature is not None:
            before = path.lstat()
            if not stat.S_ISREG(before.st_mode) or _stat_signature(before) != declared_signature:
                raise StagedReadRefused('declared file changed before staged content read')
        started = time.monotonic()
        owner = staged['_resolver']
        raw = read_staged_entry(owner, path, staged, label='io-engine', sealed=sealed,
                                max_bytes=limit, lease=lease)
        try:
            if declared_signature is not None:
                after = path.lstat()
                if not stat.S_ISREG(after.st_mode) or _stat_signature(after) != declared_signature:
                    raise StagedReadRefused('declared file changed during staged content read')
        except BaseException:
            _close_sealed(raw)
            raise
        if timing is not None:
            timing['read_s'] = time.monotonic() - started
        receipt = {'path': str(path), 'bytes': len(raw), 'sha256': staged['sha256'],
                   'serving_tier': 'stage'}
        return raw, receipt, declared_signature
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise RuntimeError("PWC file receipt requires a regular file, not a symlink")
    if before.st_size > limit:
        raise RuntimeError("PWC file exceeds the explicit read buffer bound")
    signature = _stat_signature(before)
    if declared_signature is not None and signature != declared_signature:
        raise RuntimeError('PWC window file changed before its content read')
    started = time.monotonic()
    buffer = None
    try:
        buffer = SealedBuffer(before.st_size) if sealed else None
        with path.open("rb") as handle:
            if _stat_signature(os.fstat(handle.fileno())) != signature:
                raise RuntimeError("PWC file changed before its content read")
            if buffer is None:
                raw = handle.read(before.st_size + 1)
                exact = len(raw) == before.st_size
            else:
                exact = buffer.fill(handle.fileno())
            if (not exact
                    or _stat_signature(os.fstat(handle.fileno())) != signature
                    or _stat_signature(path.lstat()) != signature):
                raise RuntimeError("PWC file changed during its content read")
        if timing is not None:
            timing["read_s"] = time.monotonic() - started
        # The serialized buffer is private to this read and released after its
        # decoder returns. No whole-cache byte store. A sealed buffer is hashed
        # on the pass that sealed it: the bytes a decoder maps are the bytes
        # this digest names, and nothing can write them after.
        if buffer is None:
            digest = bytes_sha256hex(raw)
        else:
            digest, raw = buffer.seal(), buffer
        receipt = {"path": str(path), "bytes": len(raw), "sha256": digest}
    except BaseException:
        if buffer is not None:
            buffer.close()
        raise
    return raw, receipt, signature


def load_file(path: Path, limit: int, *, binding, decode, declared_signature=None,
              lease=None, timing: dict | None = None, sealed: bool = False):
    """Read one declared file from the tier that serves it, then decode it.

    Returns ``(value, (receipt, signature, detail))`` where ``decode(raw,
    receipt, staged)`` returned ``(value, detail)``. The decoder runs on the
    bytes :func:`read_file` just hashed; for a staged copy it raises
    ``StagedReadRefused`` on a fence of its own, which refuses like a read
    fence does. With ``sealed`` the decoder gets a :class:`SealedBuffer`,
    closed here once it returns or raises: a value that maps it keeps its
    pages, and nothing else does.

    Without ``PRISMAQUANT_STAGED_MANIFEST`` no resolver exists and the bytes
    are the pool's. A resolver exists only under the active allowed-tier
    policy, and that policy refuses every read the manifest does not serve.

    Under the active allowed-tier policy the read requires ``binding``, the
    caller's expected digest: without it a staged copy would be admitted on
    the map's word alone.
    """
    from .residency_map import residency_resolver
    from .staged_tier_policy import policy_is_active, refuse_pool_bulk_read
    resolver = residency_resolver()
    strict = policy_is_active()
    if strict and binding is None:
        # Without the digest the caller already requires, a staged
        # copy would be admitted on the map's word alone. The run
        # leg binds every render through ``require_file_load_sha256``;
        # the digest-less prepare leg runs outside campaign scope.
        raise refuse_pool_bulk_read(str(path), "missing-digest-binding")
    staged = None
    if strict and lease is not None:
        # Pinned by a group lease with the entry the pin was built from: a
        # map recomposed since then cannot unserve bytes the pin holds, and
        # asking again would refuse a perfectly pinned read.
        staged = lease[2]
    elif resolver is not None:
        staged = resolver.staged_read(path, expected_sha256=binding)
    if staged is not None:
        try:
            raw, receipt, signature = read_file(
                path, limit, declared_signature=declared_signature, staged=staged,
                lease=lease, timing=timing, sealed=sealed)
            try:
                value, detail = decode(raw, receipt, True)
            finally:
                _close_sealed(raw)
        except StagedReadRefused as refusal:
            resolver.record_fallback(path, str(refusal))
            raise refuse_pool_bulk_read(str(path), str(refusal))
        return value, (receipt, signature, detail)
    if strict:
        raise refuse_pool_bulk_read(
            str(path), "readset-not-staged" if resolver is None
            else "staged-not-serving")
    raw, receipt, signature = read_file(
        path, limit, declared_signature=declared_signature, staged=None, timing=timing,
        sealed=sealed)
    try:
        value, detail = decode(raw, receipt, False)
    finally:
        _close_sealed(raw)
    return value, (receipt, signature, detail)


class _LeaseRef:
    """The declared file one group-lease member stands for."""
    __slots__ = ("path",)

    def __init__(self, path: str):
        self.path = path


def pin_group(members, live_leases, *, counters=None):
    """Pin a set of staged files under one reader lease (PQ #1210).

    Group files in one native descriptor window through the same
    ``staged_lease.enter_group_lease`` used by the exact activation cache.
    Cache eviction pins belong to the external fluxcache owner; shared-phase
    retention belongs to the declared phase lifetime.

    ``members`` is ``[(declared path, expected sha256), ...]``. Returns
    ``{declared path: (lease window, map key, staged entry)}`` for the reads
    to open under, or ``None`` when no group applies: the policy is inactive,
    no resolver is bound, fewer than two files are staged with a bound digest,
    or the batched lease refused. Every individual read still opens through
    the immutable resolver, checks descriptor identity and hashes the bytes
    against the declared digest. A group does not supply read authority by
    itself.
    ``live_leases`` receives every lease entered; :func:`unpin` exits them.
    """
    from .staged_tier_policy import policy_is_active
    if not policy_is_active():
        return None
    from .residency_map import residency_resolver
    resolver = residency_resolver()
    if resolver is None:
        return None
    pinned, seen = [], set()
    for path, binding in members:
        if binding is None or path in seen:
            continue
        staged = resolver.staged_read(Path(path), expected_sha256=binding)
        if staged is None:
            continue
        seen.add(path)
        pinned.append((_LeaseRef(path), staged))
    if len(pinned) < 2:
        return None
    from .staged_lease import enter_group_lease
    assignments = enter_group_lease(resolver, pinned, live_leases, counters=counters)
    if assignments is None:
        return None
    staged_by_path = {ref.path: staged for ref, staged in pinned}
    return {ref.path: (lease_window, lease_key, staged_by_path[ref.path])
            for ref, (lease_window, lease_key) in assignments.items()}


def unpin(live_leases) -> None:
    """Close every pinned lease's descriptors and release its one ref.

    Every lease is exited even when one fails; the first failure is raised
    last.
    """
    failure = None
    while live_leases:
        try:
            live_leases.pop().__exit__(None, None, None)
        except Exception as exc:  # noqa: BLE001 -- raised below
            if failure is None:
                failure = exc
    if failure is not None:
        raise failure


# --------------------------------------------------------------------------
# An ordered stream, read ahead
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ReadEntry:
    """One file a stream delivers.

    ``key`` names the entry in errors and in delivery. ``path`` is the
    declared file, ``size`` its length (the serialized buffer the read holds)
    and ``limit`` the read bound. ``held_bytes`` bounds what the decoded value
    holds until the consumer takes it. ``expected_sha256`` is the digest the
    read is held to (``None`` only where the tier policy allows it).
    ``decoder(raw, receipt, staged) -> (value, detail)`` turns the verified
    bytes into the value, and ``derive(value, observed) -> dict`` (optional)
    computes what is derived from this one load on the reading thread.
    ``group`` is the delivery unit: a consumer takes a group whole.
    ``declared_stat`` is the stat the caller priced the file on; the read
    refuses a file that changed since. ``measure(value) -> int`` (optional)
    is the bytes the decoded value actually holds, at most ``held_bytes``;
    without it the charge is taken as held. ``tier_hint`` names the tier the
    caller expects (reporting only; the residency map decides).

    The decoder receives a :class:`SealedBuffer`, which the engine closes
    when the decoder returns. A decoder that maps it (``path``) holds the
    file's pages in its value; one that copies it holds its copy. The read in
    flight is charged ``size + held_bytes`` either way, which overstates a
    mapping decoder by ``size`` for the reads in flight only.

    ``reader() -> (value, observed)`` makes a range entry (module
    docstring): ``path``, ``decoder`` and ``expected_sha256`` are ``None``,
    ``size`` is the bytes it reads and ``held_bytes`` what its value holds.
    """

    key: Hashable
    path: str | None
    size: int
    limit: int
    held_bytes: int
    expected_sha256: str | None
    decoder: Callable[[bytes, dict, bool], tuple[Any, Any]] | None
    group: Hashable
    declared_stat: Any = None
    derive: Callable[[Any, tuple], dict] | None = None
    measure: Callable[[Any], int] | None = None
    tier_hint: str | None = None
    reader: Callable[[], tuple[Any, Any]] | None = None

    @property
    def raw_bytes(self) -> int:
        """The serialized buffer this read holds in flight: none for a range."""
        return 0 if self.reader is not None else self.size


@dataclass
class Delivered:
    """A verified, decoded entry, handed to the consumer in stream order."""

    entry: ReadEntry
    value: Any
    observed: tuple
    derived: dict | None


class ReadBudget(Protocol):
    """What a stream may hold, read live.

    ``headroom_bytes(held_bytes)`` is how many more bytes the stream may read
    ahead now, given the ``held_bytes`` its entries hold: read ahead and not
    taken, plus taken and not yet released. A budget that reads the process
    sees those bytes in its reading already. ``buffer_bytes`` bounds the
    serialized buffers in flight at once.
    """

    buffer_bytes: int

    def headroom_bytes(self, held_bytes: int) -> int: ...


_PENDING, _READING, _DONE, _FAILED, _DELIVERED = range(5)


class ReadStream:
    """One ordered stream's read-ahead state. Build it with :func:`read_stream`."""

    def __init__(self, engine: "IOEngine", entries, budget, ready, lease_counters=None):
        entries = tuple(entries)
        if not entries or not all(isinstance(entry, ReadEntry) for entry in entries):
            raise TypeError("an io stream needs a nonempty sequence of ReadEntry")
        if type(budget.buffer_bytes) is not int or budget.buffer_bytes <= 0:
            raise ValueError("an io stream budget needs positive serialized buffer bytes")
        if len({entry.key for entry in entries}) != len(entries):
            raise ValueError("io stream entry keys must be unique")
        groups: list = []
        members: dict = {}
        for index, entry in enumerate(entries):
            if entry.reader is not None:
                if not callable(entry.reader) or any(
                        value is not None for value in (
                            entry.path, entry.decoder, entry.expected_sha256)):
                    raise ValueError(
                        f"io range entry {entry.key!r} names a path, a decoder or a "
                        "digest; its reader reads and verifies its own bytes")
            elif entry.path is None or entry.decoder is None:
                raise ValueError(f"io entry {entry.key!r} needs a path and a decoder")
            if entry.group not in members:
                groups.append(entry.group)
                members[entry.group] = []
            elif groups[-1] != entry.group:
                raise ValueError(f"io stream group {entry.group!r} is not contiguous")
            if entry.raw_bytes > budget.buffer_bytes:
                raise ValueError(
                    f"io entry {entry.key!r}: its serialized buffer exceeds the budget's")
            members[entry.group].append(index)
        self._engine = engine
        self._lease_counters = lease_counters
        self._entries = entries
        self._budget = budget
        self._ready = ready
        self._groups = groups
        self._members = members
        self._state = [_PENDING] * len(entries)
        self._values: list = [None] * len(entries)
        self._errors: list = [None] * len(entries)
        self._reads = [0] * len(entries)
        # Group lifecycle: closed -> gating -> open -> drained (pins released),
        # or deferred when ``ready`` says the group is not staged yet.
        self._group_state = {group: "closed" for group in groups}
        self._leases: dict = {group: None for group in groups}
        self._live: dict = {group: [] for group in groups}
        self._outstanding = {group: 0 for group in groups}
        # Pins a reading thread is releasing outside the lock; a take and a
        # close wait for them, so no pin outlives the reads it protects.
        self._releasing = {group: 0 for group in groups}
        self._demanded: set = set()
        self._taken = 0
        self._gating = False
        self._active = 0
        self._inflight_raw = 0
        self._inflight_charge = 0
        self._held = 0
        self._held_actual = 0
        # Bytes of the group taken last, until the consumer releases it: its
        # values are the consumer's, and they hold memory until then.
        self._unreleased = 0
        self._actual = [0] * len(entries)
        self._paused = 0
        self._cond = threading.Condition()
        self._cancel = threading.Event()
        self._closed = False
        self._scheduler_error = None
        self._consumer_waiting = False
        self._took_at = None
        self._took_bytes = 0
        self._busy_min_s = None
        # When the last take returned; the next take's start closes the
        # consumer's work interval (``consumer_work_s``, PQ #1533).
        self._returned_at = None
        self._worked = False
        # Exposed-wait sink (PQ #1292): ``wait_sink(kind, start_unix, end_unix,
        # info)``, called once per take with the interval the consumer sat
        # blocked and the rates the wait bound derives from. None costs nothing.
        self.wait_sink = None
        # Monotonic start of the current interval with a read in flight;
        # ``read_wall_s`` sums those intervals (union, not thread-seconds).
        self._read_wall_from = None
        # The lowest index still pending: everything before it is being
        # read, read, or delivered. A reclaimed entry moves it back.
        self._cursor = 0
        self.counters = {
            "schema": "prismaquant.io_engine_stream.v1",
            "entries": len(entries), "groups": len(groups),
            "pool_width": engine.width,
            "entries_read": 0, "bytes_read": 0, "read_s": 0.0,
            "read_wall_s": 0.0,
            "rereads": 0, "evictions": 0, "evicted_bytes": 0,
            "ahead_deferrals": 0, "ahead_failures": 0,
            "peak_held_bytes": 0, "peak_workers": 0, "peak_workers_consumer_busy": 0,
            "consumer_wait_s": 0.0, "consumed_bytes": 0, "consumer_busy_s": 0.0,
            "consumer_work_s": 0.0, "consumer_steady_wait_s": 0.0,
            "groups_taken": [],
        }
        # A budget that derives a growth reserve from this stream's measured
        # consumer growth binds to it here (PQ #2602); the others are not asked.
        bind = getattr(budget, "bind_growth_source", None)
        if bind is not None:
            bind(self)

    # -- consumer side ----------------------------------------------------

    def __enter__(self) -> "ReadStream":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def group_keys(self, group) -> tuple:
        """The keys of ``group``'s entries, in stream order."""
        return tuple(self._entries[i].key for i in self._members.get(group, ()))

    def next_group(self):
        """The group the consumer takes next, or ``None`` once all are taken."""
        with self._cond:
            return self._groups[self._taken] if self._taken < len(self._groups) else None

    def unread_bytes(self, group) -> int:
        """Bytes ``group``'s unread entries will still hold; marks nothing.

        An entry not read yet will hold its ``held_bytes``; one in flight is
        charged its serialized buffer too, which a reading of the process
        may not see yet. Another stream's budget subtracts this for the group
        this stream's consumer needs next, so a stream read in parallel
        leaves it room (Stage B's spill replay leaves the next window's
        renders theirs, PQ #1348).
        """
        with self._cond:
            total = 0
            for i in self._members.get(group, ()):
                entry = self._entries[i]
                if self._state[i] in (_PENDING, _FAILED):
                    total += entry.held_bytes
                elif self._state[i] == _READING:
                    total += entry.raw_bytes + entry.held_bytes
            return total

    def window_growth_bytes(self) -> int:
        """The charged bytes the consumer's next window is expected to grow by (PQ #2602).

        Derivation (``GuardReadBudget`` subtracts this from the live reading;
        docs/ARCHITECTURE.md states the same):

        * An eviction happens only when the guard's headroom fell below the
          read-ahead the stream held, that is, when the consumer grew past
          what the read-ahead was admitted against. ``evicted_bytes`` is the
          charged size of what that growth forced out.
        * A window is a group taken, so the growth per window is the
          evicted bytes over ``max(1, groups taken)``, rounded up (a mean:
          it rises as evictions rise and falls as clean windows pass).
        * It never exceeds ``peak_held_bytes``: one window's reclaim cannot
          free more than the deepest read-ahead the stream ever held, so a
          reread-inflated total cannot reserve the stream down to nothing.
        * Zero with no eviction observed (nothing measured), and zero once
          no group is left to take or the stream is closed (no next window
          to grow in). It reads counters under the lock and marks nothing.

        Admission against ``live - growth`` leaves the guard that much room
        for the next window, so growth up to the measured mean does not
        push the guard into reclaiming read-ahead already read. The bytes of
        the group last taken stay charged through ``held_bytes`` plus
        ``_unreleased`` until :meth:`release`, not through this term.
        """
        with self._cond:
            if self._closed or self._taken >= len(self._groups):
                return 0
            windows = max(1, self._taken)
            per_window = -(-self.counters["evicted_bytes"] // windows)
            return min(per_window, self.counters["peak_held_bytes"])

    def _check_open(self):
        if self._scheduler_error is not None:
            raise self._scheduler_error
        if self._closed:
            raise RuntimeError("io stream is closed")

    def demand(self, group) -> tuple[int, int]:
        """Protect the next group and settle reads for the consumer's memory check.

        Return unread (held bytes, serialized bytes). Only take resumes reads
        and admits this group against the consumer's reservation.
        """
        with self._cond:
            self._check_open()
            if self._taken >= len(self._groups) or self._groups[self._taken] != group:
                raise RuntimeError(f"io stream group {group!r} is not the next in order")
            self._demanded.add(group)
            while self._active:
                self._cond.wait()
                self._check_open()
            unread = [self._entries[i] for i in self._members[group]
                      if self._state[i] not in (_DONE, _DELIVERED)]
            return (sum(entry.held_bytes for entry in unread),
                    sum(entry.size for entry in unread))

    def paused(self):
        """A context in which nothing is read and no read is in flight.

        Yields the bytes the stream holds read ahead (measured where the
        entries say how), so a caller can take a reading of the process
        without the stream in it. A group gate may still be waiting for its
        staging: it allocates nothing, and the reads it would start wait for
        the pause to end.
        """
        @contextmanager
        def pause():
            with self._cond:
                self._paused += 1
                while self._active:
                    self._cond.wait()
                held = self._held_actual
            try:
                yield held
            finally:
                with self._cond:
                    self._paused -= 1
                    self._pump()
        return pause()

    def take(self, group) -> list[Delivered]:
        """Block until ``group`` is read and verified, then hand it over.

        ``group`` must be the next group in stream order. The delivered values
        belong to the consumer from here on; the stream forgets them. The first
        failed entry, in order, raises :class:`EntryError`.
        """
        with self._cond:
            self._check_open()
            if self._taken >= len(self._groups) or self._groups[self._taken] != group:
                raise RuntimeError(f"io stream group {group!r} is not the next in order")
            now = time.monotonic()
            work_before = None
            if self._returned_at is not None:
                # Take to take, whether or not the consumer released early:
                # the time it spent outside the engine (PQ #1533).
                work_before = now - self._returned_at
                self.counters["consumer_work_s"] += work_before
                self._returned_at = None
                self._worked = True
            if self._took_at is not None:
                self._release_locked(now)
            self._demanded.add(group)
            if self._group_state[group] == "deferred":
                self._group_state[group] = "closed"
            started = now
            started_unix = time.time()
            first_fill = not self._worked
            self._consumer_waiting = True
            try:
                self._pump()
                indices = self._members[group]
                while self._releasing[group] or (
                        self._scheduler_error is None
                        and not all(self._state[i] in (_DONE, _FAILED) for i in indices)):
                    self._cond.wait()
                    if self._closed:
                        raise RuntimeError("io stream closed while its consumer waited")
                self._check_open()
            finally:
                self._consumer_waiting = False
            waited = time.monotonic() - started
            ended_unix = time.time()
            nbytes = sum(self._entries[i].size for i in indices)
            wall = self.counters["read_wall_s"]
            if self._read_wall_from is not None:
                # A read still in flight: its interval counts toward the rate
                # (bytes_read holds only finished reads, so this errs low).
                wall += time.monotonic() - self._read_wall_from
            load_rate = self.counters["bytes_read"] / wall if wall > 0 else None
            self.counters["consumer_wait_s"] += waited
            if self._worked:
                # The first take waits for the stream to fill whatever the
                # width; only waits after a work interval weigh the
                # consumer's core (``_width``, PQ #1533).
                self.counters["consumer_steady_wait_s"] += waited
            self.counters["groups_taken"].append(
                {"group": _jsonable(group), "wait_s": waited, "bytes": nbytes,
                 "entries": len(indices),
                 "reread_entries": sum(1 for i in indices if self._reads[i] > 1),
                 "at_unix": started_unix, "first_fill": first_fill,
                 "work_before_s": work_before, "load_bytes_per_s": load_rate})
            sink = self.wait_sink
            if sink is not None:
                sink("window-load", started_unix, ended_unix,
                     {"bytes": nbytes, "first_fill": first_fill,
                      "work_before_s": work_before,
                      "load_bytes_per_s": load_rate})
            for i in indices:
                if self._state[i] == _FAILED:
                    raise EntryError(self._entries[i].key, self._errors[i])
            delivered = []
            for i in indices:
                value, observed, derived = self._values[i]
                self._values[i] = None
                self._state[i] = _DELIVERED
                self._held -= self._entries[i].held_bytes
                self._held_actual -= self._actual[i]
                delivered.append(Delivered(self._entries[i], value, observed, derived))
            self._demanded.remove(group)
            self._taken += 1
            self._took_at = self._returned_at = time.monotonic()
            self._took_bytes = nbytes
            self._unreleased = sum(self._entries[i].held_bytes for i in indices)
            self._pump()
            # Reads in flight as the consumer goes back to work, including
            # any started while it waited (PQ #1533).
            self.counters["peak_workers_consumer_busy"] = max(
                self.counters["peak_workers_consumer_busy"], self._active)
            return delivered

    def release(self) -> None:
        """The consumer is done with the group it took last, and has dropped it.

        The budget charges a taken group until here, so the consumer drops
        its values first; taking the next group releases the last one too.
        """
        with self._cond:
            if self._took_at is not None:
                self._release_locked(time.monotonic())
            self._pump()

    def _release_locked(self, now) -> None:
        busy = now - self._took_at
        self._took_at = None
        self._unreleased = 0
        self.counters["consumed_bytes"] += self._took_bytes
        self.counters["consumer_busy_s"] += busy
        self._busy_min_s = busy if self._busy_min_s is None else min(self._busy_min_s, busy)

    def held_bytes(self) -> int:
        """Decoded bytes read ahead and not yet taken (reclaimable)."""
        with self._cond:
            return self._held

    def held_actual_bytes(self) -> int:
        """Bytes the read-ahead values actually hold (``ReadEntry.measure``)."""
        with self._cond:
            return self._held_actual

    def reclaim(self, shortfall_bytes: int) -> int:
        """Drop read-ahead entries, farthest first, until ``shortfall_bytes`` is freed.

        Only entries of groups the consumer has not asked for are dropped;
        they are read again later. Returns the bytes freed (charged bytes).
        """
        freed = 0
        dropped = []
        with self._cond:
            if self._closed:
                return 0
            for i in range(len(self._entries) - 1, -1, -1):
                if freed >= shortfall_bytes:
                    break
                entry = self._entries[i]
                if self._state[i] != _DONE or entry.group in self._demanded:
                    continue
                dropped.append(self._values[i])
                self._values[i] = None
                self._state[i] = _PENDING
                self._cursor = min(self._cursor, i)
                self._held -= entry.held_bytes
                self._held_actual -= self._actual[i]
                freed += entry.held_bytes
                self.counters["evictions"] += 1
                self.counters["evicted_bytes"] += entry.held_bytes
        dropped = None  # the values die here, outside the lock
        return freed

    def close(self) -> None:
        """Stop reading ahead, wait for reads in flight, release every pin."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cancel.set()
            self._cond.notify_all()
            while self._active or self._gating or any(self._releasing.values()):
                self._cond.wait()
            self._values = [None] * len(self._entries)
            self._held = self._held_actual = self._unreleased = 0
            groups = list(self._groups)
        failure = None
        for group in groups:
            try:
                unpin(self._live[group])
            except Exception as exc:  # noqa: BLE001 -- raised below
                if failure is None:
                    failure = exc
        self.counters["per_stream_bytes_per_s"] = self._stream_rate()
        busy = self.counters["consumer_busy_s"]
        self.counters["consumption_bytes_per_s"] = (
            self.counters["consumed_bytes"] / busy if busy > 0 else None)
        if failure is not None:
            raise failure

    # -- scheduling (lock held) ------------------------------------------

    def _stream_rate(self):
        seconds = self.counters["read_s"]
        return self.counters["bytes_read"] / seconds if seconds > 0 else None

    def _width(self) -> int:
        """The reads this stream may run at once: the pool, less the consumer's core when it works.

        The consumer runs on a core of the same affinity the pool is sized
        by. The engine measures where the consumer's time goes: waiting in
        :meth:`take` after its first work interval
        (``consumer_steady_wait_s``; the first take waits for the stream to
        fill at any width) or working between one take's return and the next
        take (``consumer_work_s``). A core held back for
        the consumer idles for its wait share; a core given to the reads
        costs the consumer its work share in contention. So the core is held
        back while the measured work share is the larger, and given to the
        reads while the wait share is. The decision is the measured shares,
        not the consumer's state at this instant: a read started during a
        short wait runs on into the consumer's next work interval. Before
        the consumer has finished one work interval the core is held back,
        as it always was (PQ #1533).
        """
        pool = self._engine.width
        if not self._worked:
            return max(1, pool - 1)
        if self.counters["consumer_work_s"] <= self.counters["consumer_steady_wait_s"]:
            return pool
        return max(1, pool - 1)

    def _workers(self) -> int:
        """Reads to run at once, from the measured rates (module docstring)."""
        width = self._width()
        rate = self._stream_rate()
        if (self._consumer_waiting or rate is None or self._busy_min_s is None
                or self._took_at is None or self._cursor >= len(self._entries)):
            return width
        # The next group must land within the consumer's shortest measured
        # group, less the time it has already spent on the current one.
        remaining = self._busy_min_s - (time.monotonic() - self._took_at)
        if remaining <= 0:
            return width
        group = self._entries[self._cursor].group
        need = sum(self._entries[i].size for i in self._members[group]
                   if self._state[i] == _PENDING)
        return max(1, min(width, math.ceil(need / (rate * remaining))))

    def _fits(self, entry) -> bool:
        need = entry.raw_bytes + entry.held_bytes
        held = self._held + self._unreleased
        return need <= self._budget.headroom_bytes(held) - self._inflight_charge

    def _pump(self) -> None:
        if self._closed or self._paused or self._scheduler_error is not None:
            return
        if self._demanded and not self._consumer_waiting:
            return
        workers = self._workers()
        while self._cursor < len(self._entries) and self._state[self._cursor] != _PENDING:
            self._cursor += 1
        for index in range(self._cursor, len(self._entries)):
            if self._state[index] != _PENDING:
                continue
            entry = self._entries[index]
            group = entry.group
            taking = self._consumer_waiting and group in self._demanded
            gstate = self._group_state[group]
            if gstate == "deferred" and not taking:
                return
            if gstate in ("closed", "drained", "deferred"):
                if self._gating or (not taking and not self._fits(entry)):
                    return
                self._engine.submit(self._gate, group)
                self._gating = True
                self._group_state[group] = "gating"
                return
            if gstate == "gating":
                return
            if self._active >= workers:
                return
            raw = entry.raw_bytes
            if raw and self._inflight_raw and self._inflight_raw + raw > self._budget.buffer_bytes:
                return
            if not taking and not self._fits(entry):
                return
            if self._active == 0:
                self._read_wall_from = time.monotonic()
            self._engine.submit(self._read, index)
            self._state[index] = _READING
            self._active += 1
            self.counters["peak_workers"] = max(self.counters["peak_workers"], self._active)
            if not self._consumer_waiting:
                # Reads started while the consumer works, which _width holds
                # to the pool less the consumer's core when its work share
                # leads (PQ #1533).
                self.counters["peak_workers_consumer_busy"] = max(
                    self.counters["peak_workers_consumer_busy"], self._active)
            self._inflight_raw += raw
            self._inflight_charge += raw + entry.held_bytes
            self._outstanding[group] += 1

    # -- worker side ------------------------------------------------------

    def _gate(self, group) -> None:
        error, ready, leases, live = None, True, None, []
        try:
            if self._ready is not None:
                ready = bool(self._ready(group, self._cancel))
            files = [(self._entries[i].path, self._entries[i].expected_sha256)
                     for i in self._members[group] if self._entries[i].reader is None]
            if ready and not self._cancel.is_set() and files:
                # A range entry names no file: there is nothing to pin.
                leases = pin_group(files, live, counters=self._lease_counters)
        except CancelledError:
            ready = False
        except BaseException as exc:  # noqa: BLE001 -- surfaced at the consumer
            error = exc.with_traceback(None) if isinstance(exc, TerminalReadError) else exc
        with self._worker_completion(group):
            self._gating = False
            self._live[group].extend(live)
            if error is not None:
                if group in self._demanded or isinstance(error, TerminalReadError):
                    if group not in self._demanded:
                        self.counters["ahead_failures"] += 1
                    for i in self._members[group]:
                        if self._state[i] == _PENDING:
                            self._state[i] = _FAILED
                            self._errors[i] = error
                    self._group_state[group] = "drained"
                else:
                    self.counters["ahead_failures"] += 1
                    self._group_state[group] = "deferred"
            elif not ready and group not in self._demanded:
                self.counters["ahead_deferrals"] += 1
                self._group_state[group] = "deferred"
            else:
                self._leases[group] = leases
                self._group_state[group] = "open"

    def _read(self, index) -> None:
        entry = self._entries[index]
        timing: dict = {}
        error = result = None
        actual = 0
        try:
            if self._cancel.is_set():
                raise CancelledError("io stream closed")
            if entry.reader is not None:
                started = time.perf_counter()
                value, observed = entry.reader()
                timing["read_s"] = time.perf_counter() - started
            else:
                leases = self._leases.get(entry.group) or {}
                decode = (entry.decoder if entry.expected_sha256 is None
                          else partial(_verified_decode, entry.expected_sha256,
                                       entry.decoder))
                value, observed = load_file(
                    Path(entry.path), entry.limit, binding=entry.expected_sha256,
                    decode=decode,
                    declared_signature=(None if entry.declared_stat is None
                                        else _stat_signature(entry.declared_stat)),
                    lease=leases.get(entry.path), timing=timing, sealed=True)
            derived = entry.derive(value, observed) if entry.derive is not None else None
            actual = entry.held_bytes if entry.measure is None else int(entry.measure(value))
            if not 0 <= actual <= entry.held_bytes:
                raise RuntimeError(
                    f"decoded value holds {actual} bytes, beyond its {entry.held_bytes}-byte charge")
            result = (value, observed, derived)
        except BaseException as exc:  # noqa: BLE001 -- surfaced at the consumer
            error = exc.with_traceback(None) if isinstance(exc, TerminalReadError) else exc
        value = observed = derived = None
        group = entry.group
        with self._worker_completion(group):
            self._active -= 1
            if self._active == 0 and self._read_wall_from is not None:
                self.counters["read_wall_s"] += time.monotonic() - self._read_wall_from
                self._read_wall_from = None
            self._inflight_raw -= entry.raw_bytes
            self._inflight_charge -= entry.raw_bytes + entry.held_bytes
            self._outstanding[group] -= 1
            self._reads[index] += 1
            if self._reads[index] > 1:
                self.counters["rereads"] += 1
            if "read_s" in timing:
                self.counters["entries_read"] += 1
                self.counters["bytes_read"] += entry.size
                self.counters["read_s"] += timing["read_s"]
            if self._closed:
                result = None
            elif error is None:
                self._state[index] = _DONE
                self._values[index], result = result, None
                self._held += entry.held_bytes
                self._actual[index] = actual
                self._held_actual += actual
                self.counters["peak_held_bytes"] = max(
                    self.counters["peak_held_bytes"], self._held)
            elif group in self._demanded or isinstance(error, TerminalReadError):
                self._state[index] = _FAILED
                self._errors[index] = error
                if group not in self._demanded:
                    self.counters["ahead_failures"] += 1
            else:
                # Read ahead, not asked for yet: the consumer's own read of
                # this group decides (module docstring).
                self._state[index] = _PENDING
                self._cursor = min(self._cursor, index)
                self.counters["ahead_failures"] += 1
                self._group_state[group] = "deferred"

    @contextmanager
    def _worker_completion(self, group):
        """Publish the result or the first scheduling failure and release finished pins."""
        live = None
        try:
            with self._cond:
                yield
                try:
                    self._pump()
                except BaseException as exc:
                    self._scheduler_error = exc.with_traceback(None)
                    self._cancel.set()
                live = self._drained(group)
                self._cond.notify_all()
        finally:
            if live:
                self._unpin_quietly(group, live)

    def _drained(self, group):
        """Detach the pins when no read of this group is in flight or due."""
        if self._outstanding[group]:
            return
        if self._group_state[group] not in ("open", "deferred", "drained"):
            return
        if (self._group_state[group] == "open" and not self._cancel.is_set()
                and any(self._state[i] == _PENDING for i in self._members[group])):
            return
        if self._group_state[group] == "open":
            self._group_state[group] = "drained"
        self._leases[group] = None
        live, self._live[group] = self._live[group], []
        if live:
            self._releasing[group] += 1
        return live

    def _unpin_quietly(self, group, live) -> None:
        """Release the detached pins outside the lock."""
        failure = None
        try:
            unpin(live)
        except BaseException as exc:  # noqa: BLE001 -- a stuck pin fails the take
            failure = exc
        with self._cond:
            self._releasing[group] -= 1
            if failure is not None:
                for i in self._members[group]:
                    if self._state[i] in (_PENDING, _DONE):
                        self._state[i] = _FAILED
                        self._errors[i] = failure
            self._cond.notify_all()


def _verified_decode(expected, decoder, raw, receipt, staged):
    """Hold the bytes just hashed to the entry's digest, then decode them.

    The digest is the one :func:`read_file` computed on these bytes, so the
    check costs a comparison, and bytes that are not the expected ones are
    never deserialized.
    """
    if receipt["sha256"] != expected:
        raise RuntimeError(
            f"checksum changed: read sha256 {receipt['sha256']}, expected {expected}")
    return decoder(raw, receipt, staged)


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _digest_verify_workers() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def submit_tracked(pool, fn, *args):
    """Run only if submit returned a future. A thread start can fail after the pool queues the call."""
    accepted = Future()

    def run(*args):
        if accepted.result():
            return fn(*args)

    try:
        future = pool.submit(run, *args)
    except BaseException:
        accepted.set_result(False)
        raise
    accepted.set_result(True)
    return future


class IOEngine:
    """The process's one IO thread pool and its read streams."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pool: ThreadPoolExecutor | None = None
        # The whole CPU set: a stream holds its consumer's core back itself,
        # and only while the consumer works (``ReadStream._width``, PQ #1533).
        self.width = _digest_verify_workers()

    def submit(self, fn, *args):
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self.width, thread_name_prefix="pq-io")
            return self._pool.submit(fn, *args)

    def read_stream(self, entries: Iterable[ReadEntry], *, budget: ReadBudget,
                    ready: Callable[[Hashable, threading.Event], bool] | None = None,
                    lease_counters: dict | None = None) -> ReadStream:
        """Start reading ``entries`` ahead, in order, within ``budget``.

        ``ready(group, cancel)`` (optional) is called on a pool thread before
        a group's first read; it returns whether the group's files are staged
        and may wait for them, and a set ``cancel`` asks it to stop (raising
        ``CancelledError``). The stream starts reading at once; use it as a
        context manager so it is closed. ``lease_counters`` is the report a
        group pin adds to (``staged_lease.enter_group_lease``).
        """
        stream = ReadStream(self, entries, budget, ready, lease_counters)
        with stream._cond:
            stream._pump()
        return stream


ENGINE = IOEngine()


def ordered_map(fn, items, *, workers=8):
    """Apply ``fn`` on at most ``workers`` threads. Yield the results, or raise the first error, in input order."""
    items = list(items)
    if min(workers, len(items)) <= 1:
        yield from map(fn, items)
        return
    windows = ordered_io_windows(items, lambda pool, item: pool.submit(fn, item).result, min(workers, len(items)))
    with closing(windows):
        yield from (value for _, value in windows)


def ordered_io_windows(items, submit, workers):
    """Submit one window at a time. Resolve each item on the caller's thread in input order.

    Each submit returns ``(resolve, cancel)`` (or a bare ``resolve`` callable).
    Closing the iterator or raising from an earlier item cancels every unconsumed
    trailing item before joining the worker pool.
    """
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = []
    consumed = 0
    try:
        items = iter(items)
        while True:
            pending = []
            consumed = 0
            error = None
            try:
                for item in islice(items, workers):
                    submitted = submit(pool, item)
                    if isinstance(submitted, tuple):
                        resolve, cancel = submitted
                    else:
                        resolve, cancel = submitted, None
                    pending.append((item, resolve, cancel))
            except Exception as exc:
                error = exc  # Preparation failed after the preceding items were submitted.
            for index, (item, resolve, _) in enumerate(pending):
                value = resolve()
                consumed = index + 1
                yield item, value
            if error is not None:
                raise error
            if len(pending) < workers:
                return
    finally:
        for _, _, cancel in pending[consumed:]:
            if cancel is not None:
                cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def read_stream(entries: Iterable[ReadEntry], *, budget: ReadBudget, ready=None,
                lease_counters=None) -> ReadStream:
    """:meth:`IOEngine.read_stream` on the process's one engine."""
    return ENGINE.read_stream(entries, budget=budget, ready=ready,
                              lease_counters=lease_counters)


def publish_copy(source, destination, *, length, sha256, source_identity,
                 destination_directory_identity):
    """Copy and hash on the existing IO owner, then publish without replacement."""
    import secrets
    from .staged_manifest import open_regular, open_directory
    if (not isinstance(destination_directory_identity, (tuple, list)) or
            len(destination_directory_identity) != 2 or
            any(type(value) is not int or value <= 0 for value in destination_directory_identity)):
        raise ValueError('copy requires the saved destination directory identity')
    source, destination = Path(source), Path(destination)
    fd = open_regular(str(source))
    directory = target_fd = None
    temporary = None
    try:
        before = _stat_signature(os.fstat(fd))
        if list(before) != list(source_identity) or before[2] != length:
            raise RuntimeError('copy source identity differs from writer')
        directory = open_directory(str(destination.parent), identity=destination_directory_identity)
        candidate = '.copy-' + secrets.token_hex(16)
        target_fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            0o600, dir_fd=directory)
        temporary = candidate
        actual = copy_extent(fd, target_fd, 0, length)
        if actual != sha256 or _stat_signature(os.fstat(fd)) != before:
            raise RuntimeError('copy source bytes changed')
        check = open_regular(str(source))
        try:
            if _stat_signature(os.fstat(check)) != before:
                raise RuntimeError('copy source path changed')
        finally:
            os.close(check)
        os.fchmod(target_fd, 0o444)
        os.fsync(target_fd)
        os.link(temporary, destination.name, src_dir_fd=directory, dst_dir_fd=directory,
                follow_symlinks=False)
        # Unlink changes ctime through the link count. Publish the signature
        # only after the temporary alias is gone, at the real lifetime boundary.
        os.unlink(temporary, dir_fd=directory)
        temporary = None
        os.fsync(directory)
        check = open_regular(str(destination))
        try:
            observed = _stat_signature(os.fstat(check))
            if observed != _stat_signature(os.fstat(target_fd)):
                raise RuntimeError('copy destination changed during publication')
        finally:
            os.close(check)
        return list(observed)
    finally:
        os.close(fd)
        try:
            if directory is not None:
                try:
                    if temporary is not None:
                        try:
                            current = os.stat(temporary, dir_fd=directory, follow_symlinks=False)
                            owned = os.fstat(target_fd)
                            if (current.st_dev, current.st_ino) == (owned.st_dev, owned.st_ino):
                                os.unlink(temporary, dir_fd=directory)
                        except FileNotFoundError:
                            pass
                finally:
                    os.close(directory)
        finally:
            if target_fd is not None:
                os.close(target_fd)


class FixedBudget:
    """A budget of fixed numbers: ``headroom`` bytes ahead, ``buffer_bytes`` in flight.

    For a caller with no live reading to consult (a CPU run, or a single
    window read on demand, where ``headroom`` is 0 and only demanded groups
    read). What the stream's entries hold, read ahead or taken and not yet
    released, counts against ``headroom``.
    """

    def __init__(self, *, buffer_bytes: int, headroom: int = 0):
        self.buffer_bytes = int(buffer_bytes)
        self._headroom = int(headroom)

    def headroom_bytes(self, held_bytes: int) -> int:
        return self._headroom - held_bytes


def _verify_file_digest_entry(
    path: Path, expected_sha256: str, secondary_sha256: str, expected_bytes: int
) -> bool:
    from .digests import file_sha256hex

    digest = file_sha256hex(path)
    return digest == expected_sha256 == secondary_sha256 and path.stat().st_size == expected_bytes


class DigestVerifyPool:
    """Affinity-bounded parallel whole-file SHA-256 and post-hash size verifier (PQ #1294)."""

    def __init__(self, workers: int | None = None):
        self._workers = _digest_verify_workers() if workers is None else max(1, int(workers))
        self._pool: ThreadPoolExecutor | None = None

    def __enter__(self) -> DigestVerifyPool:
        return self

    def __exit__(self, *_exc) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def verify(
        self,
        checks: list[tuple[Path, str, str, int]],
        *,
        error_message: str = "corrupt file",
    ) -> None:
        if not checks:
            return
        if self._workers <= 1 or len(checks) == 1:
            for path, primary_sha, secondary_sha, expected_bytes in checks:
                if not _verify_file_digest_entry(path, primary_sha, secondary_sha, expected_bytes):
                    raise ValueError(error_message)
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self._workers)
        window = max(4, self._workers * 4)
        submitted: dict[int, Future[bool]] = {}
        next_idx = 0

        def _submit_up_to(limit: int) -> None:
            nonlocal next_idx
            while next_idx < limit:
                path, primary_sha, secondary_sha, expected_bytes = checks[next_idx]
                submitted[next_idx] = self._pool.submit(
                    _verify_file_digest_entry, path, primary_sha, secondary_sha, expected_bytes
                )
                next_idx += 1

        try:
            for i in range(len(checks)):
                _submit_up_to(min(len(checks), i + window))
                if not submitted.pop(i).result():
                    raise ValueError(error_message)
        except BaseException:
            for fut in submitted.values():
                fut.cancel()
            if submitted:
                wait_futures(submitted.values())
            raise


# --------------------------------------------------------------------------
# Bounded ordered maps and one background writer
# --------------------------------------------------------------------------

# Here, not at the top: ``docs/ARCHITECTURE.md`` cites the lines above by number.
from collections import deque  # noqa: E402
from concurrent.futures import Executor  # noqa: E402
from contextlib import suppress  # noqa: E402
from contextvars import copy_context  # noqa: E402

# A native library reads these once, when it loads.
_SINGLE_THREAD_ENV = dict.fromkeys((
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS",
    "TORCH_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "POLARS_MAX_THREADS"), "1") | {"TOKENIZERS_PARALLELISM": "false"}
_NEVER = 2**63 - 1
_child_stop = None  # In a pool child: the shared stop indices of its map.


def _positive_io_int(name: str, value) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, not {value!r}")
    return value


def _byte_size(size) -> int:
    import operator

    size = operator.index(size)
    if size < 0:
        raise ValueError(f"{size} bytes is not a size")
    return size


def _io_chunks(items, chunksize):
    """Lists of ``chunksize`` items. An error of ``items`` is raised after the items before it."""
    chunk, error = [], None
    try:
        for item in items:
            chunk.append(item)
            del item  # The consumer of the chunk owns the item.
            if len(chunk) == chunksize:
                yield chunk
                chunk = []
    except Exception as exc:
        error = exc
    if chunk:
        yield chunk
    if error is not None:
        raise error


def _run_chunk(stop, fn, first, chunk):
    """``(results, error)`` of the items up to the first failure. An item above a ``stop`` index does not run.

    Each item is dropped before its result is published.
    """
    chunk.reverse()
    results = []
    while chunk and first + len(results) <= min(stop):
        try:
            results.append(fn(chunk.pop()))
        except BaseException as exc:
            with suppress(Exception):  # An error class can refuse attributes.
                exc.add_note(f"ordered map item {first + len(results)}")
            return results, exc
    return results, None


def _drop_worker_frames(error):
    """Clear the frames that called ``_run_chunk``. Their thread has ended, and the pool is a local of one of them."""
    link = error.__traceback__
    while link is not None and link.tb_frame.f_code is not _run_chunk.__code__:
        link = link.tb_next  # An error of a child has no such frame.
    frame = link and link.tb_frame
    while frame is not None:
        with suppress(RuntimeError):  # An inline run: the caller still runs.
            frame.clear()
        frame = frame.f_back


class _RebuiltError:
    """Unpickles as ``error``, for a class whose ``__init__`` does not accept ``error.args``."""

    def __init__(self, error):
        self.error = error

    def __reduce__(self):
        return _rebuild_error, (type(self.error), self.error.args, vars(self.error))


def _rebuild_error(cls, args, state):
    error = cls.__new__(cls, *args)
    error.args = args
    error.__dict__.update(state)
    return error


class _ChildError:
    """Unpickles as ``error``, with the traceback of the child as its cause."""

    def __init__(self, error):
        import pickle
        import traceback

        self.text = "".join(traceback.format_exception(error))
        for form in (error, _RebuiltError(error)):
            try:
                self.data = pickle.dumps(form)
                copy = pickle.loads(self.data)
                if type(copy) is type(error) and str(copy) == str(error):
                    return
            except Exception:  # noqa: BLE001, S112 -- the next form, or the text alone
                continue
        self.data = b""

    def __reduce__(self):
        return _load_error, (self.data, self.text)


def _load_error(data, text):
    """An error here would break the pool, so an error that does not load becomes its text."""
    import pickle

    try:
        error = pickle.loads(data)
        error.__cause__ = RuntimeError(f"traceback of the child:\n{text}")
    except Exception:  # noqa: BLE001 -- the text names the first error
        error = RuntimeError(f"an ordered map item failed with an error that does not pickle:\n{text}")
    return error


def _run_child_chunk(fn, first, chunk):
    stop = _child_stop.get_obj()
    results, error = _run_chunk(stop, fn, first, chunk)
    if error is None:
        return results, None
    with _child_stop.get_lock():  # Before this child takes the next chunk.
        stop[0] = min(stop[0], first + len(results))
    return results, _ChildError(error)


class _PinnedName(str):
    """A process name that sets the thread limits in the child, and only there.

    A spawned child unpickles its name before it imports ``__main__`` (and so
    NumPy or Torch). A pool initializer runs after that import. The standard
    library has no argument for the environment of the child. The expression
    needs only builtins, because the child has no ``sys.path`` of the parent yet.
    Any other copy or pickle of the name gives a plain string.
    """

    def __reduce__(self):
        from multiprocessing.context import get_spawning_popen

        if get_spawning_popen() is None:
            return str, (str(self),)
        return eval, (f"__import__('os').environ.update({_SINGLE_THREAD_ENV!r}) or {str(self)!r}",)


class _PinnedContext:
    """``context``, with a :class:`_PinnedName` on each process."""

    def __init__(self, context):
        self._context = context

    def __getattr__(self, name):
        return getattr(self._context, name)

    def Process(self, *args, **kwargs):
        process = self._context.Process(*args, **kwargs)
        process.name = _PinnedName(process.name)
        return process


class _TorchCap:
    """Hold Torch at one thread when the child imports it. No variable sets its inter-op count.

    A library can look for Torch and drop the answer (``transformers`` does), so
    the hook stays until a loader has run Torch.
    """

    def find_spec(self, name, path, target=None):
        if name != "torch":
            return None
        import sys

        others = (finder for finder in sys.meta_path if finder is not self)
        spec = next(filter(None, (finder.find_spec(name, path, target) for finder in others)), None)
        if spec is not None and spec.loader is not None:
            run = spec.loader.exec_module

            def capped(module):
                run(module)
                self.apply(module)
                # A concurrent lookup can still be iterating the old list.
                sys.meta_path = [finder for finder in sys.meta_path if finder is not self]

            spec.loader.exec_module = capped
        return spec

    @staticmethod
    def apply(torch):
        torch.set_num_threads(1)
        with suppress(RuntimeError):  # ``__main__`` of the program already set it, and Torch takes it once.
            torch.set_num_interop_threads(1)


def _start_child(stop, single_thread):
    import sys

    global _child_stop
    _child_stop = stop
    if single_thread and "torch" in sys.modules:
        _TorchCap.apply(sys.modules["torch"])
    elif single_thread:
        sys.meta_path.insert(0, _TorchCap())


class _InlineExecutor(Executor):
    """Runs each call in ``submit``."""

    def submit(self, fn, /, *args):
        future: Future = Future()
        future.set_result(fn(*args))
        return future


def _ordered_map(items, start, *, window, chunksize=1, max_bytes=math.inf, size_fn=None):
    """The one loop of both maps. ``window`` counts chunks. ``start`` makes ``(pool, stop, submit)``.

    ``stop`` holds the lowest failed index. The parent owns its last entry. A
    failure anywhere in the window stops admission, cancels the queued chunks
    behind it, and keeps an item behind it that a worker already holds out of
    ``fn``. The items before it still run, so the consumer sees the error of
    the lowest failing index.
    """
    pool, stop, submit = start()
    pending: deque[tuple[int, Future, int]] = deque()
    lock = threading.RLock()

    def halt(index):
        with lock:
            stop[-1] = min(stop[-1], index)
            behind = [future for at, future, _size in pending if at > index]
        for future in behind:
            future.cancel()

    def settled(at, future):
        if not future.cancelled():
            broken = future.exception()  # A dead child, or a value that does not pickle.
            results, error = ((), broken) if broken is not None else future.result()
            if error is not None:
                halt(at + len(results))

    chunks, chunk = _io_chunks(items, chunksize), None
    results = future = failure = error = None
    first = held = size = 0
    try:
        while True:
            while error is None and len(pending) < window and held < max_bytes and min(stop) == _NEVER:
                try:
                    if chunk is None:
                        chunk = next(chunks, None)
                        if chunk is None:
                            break
                        size = 0 if size_fn is None else _byte_size(size_fn(chunk[0]))
                        if size > max_bytes:
                            raise ValueError(
                                f"an item of {size} bytes does not fit the declared limit of {max_bytes} bytes")
                        continue  # ``items`` can block: look for a failure again.
                    if held + size > max_bytes:
                        break
                    count = len(chunk)
                    future = submit(first, chunk)
                except Exception as exc:
                    error = exc  # Raised after the items before this one.
                    if chunk is not None:
                        chunk.clear()  # ``chunks`` also holds this list.
                    halt(first - 1)  # A submit that raises can leave its call in the queue.
                    break
                with lock:
                    pending.append((first, future, size))
                future.add_done_callback(partial(settled, first))
                first, held, chunk, future = first + count, held + size, None, None
            if not pending:
                break
            with lock:
                _, future, charge = pending.popleft()
            results, failure = future.result()
            future = None
            results.reverse()
            while results:
                yield results.pop()
            if failure is not None:
                raise failure
            held -= charge
        if error is not None:
            raise error
    finally:
        halt(-1)
        pool.shutdown(wait=True, cancel_futures=True)
        pending.clear()
        if failure is not None:
            _drop_worker_frames(failure)
        # An error that the caller keeps also keeps this frame.
        items = start = submit = pool = chunks = chunk = results = future = failure = error = None


def ordered_process_map(fn, items, *, max_workers=None, mp_context="spawn",
                        single_thread_children=True, max_in_flight=None, chunksize=1):
    """``map(fn, items)`` on processes, for CPU-bound Python. A lazy iterator in input order.

    * Nothing runs until the caller iterates. Consume it (``list``), or wrap it
      in ``contextlib.closing``: an error in the loop body does not close an
      iterator that a variable or a kept traceback still holds.
    * ``max_workers`` is a ceiling. The CPU affinity of the caller always caps
      it, and is the default (the CPU count, if the system cannot tell).
      ``max_workers=1`` runs inline: no process, no pickle, and the environment
      and thread counts of the caller. No other limit selects the inline run.
    * ``max_in_flight`` bounds the items submitted and not yet yielded, finished
      results included (default: two chunks per worker). ``chunksize`` items
      travel as one task; it shrinks until each worker has a chunk in the window.
    * The first failing item in input order raises its own exception, after all
      results before it. From the failure on, no later item starts. Running
      items finish before the error leaves this iterator: a pool cannot stop a
      running call. If a child cannot start, the item of that submission may
      have run.
    * ``single_thread_children`` starts each child with its native thread
      counts at 1, before the child imports ``__main__`` (and so NumPy or
      Torch). The environment of this process does not change. This needs the
      ``spawn`` method.
    * Each call starts its own children: 0.15 s, or 2 s if ``__main__`` imports
      Torch. Map many items in one call, not one call per layer.

    ``fn``, the items and the results must pickle. A result that does not fails
    its whole chunk. An error that does not pickle arrives as a
    ``RuntimeError`` with its text. A ``ContextVar`` does not reach a child.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    affinity = _digest_verify_workers()
    workers = affinity if max_workers is None else min(_positive_io_int("max_workers", max_workers), affinity)
    chunksize = _positive_io_int("chunksize", chunksize)
    window = 2 * workers * chunksize if max_in_flight is None else _positive_io_int("max_in_flight", max_in_flight)
    workers = min(workers, window)
    chunksize = min(chunksize, window // workers)
    context = mp_context or "spawn"
    if isinstance(context, str):
        context = multiprocessing.get_context(context)
    if single_thread_children and context.get_start_method() != "spawn":
        raise ValueError("single_thread_children needs the spawn start method")
    if max_workers == 1:
        return _ordered_map(items, partial(_start_threads, _InlineExecutor, fn), window=1)

    def start():
        stop = context.Array("q", [_NEVER, _NEVER])  # The children write the first entry.
        pool = ProcessPoolExecutor(
            workers, mp_context=_PinnedContext(context) if single_thread_children else context,
            initializer=_start_child, initargs=(stop, single_thread_children))
        return pool, stop.get_obj(), partial(pool.submit, _run_child_chunk, fn)

    return _ordered_map(items, start, window=window // chunksize, chunksize=chunksize)


def _start_threads(make_pool, fn):
    pool, stop = make_pool(), [_NEVER]
    return pool, stop, lambda first, chunk: pool.submit(copy_context().run, _run_chunk, stop, fn, first, chunk)


def ordered_thread_map(fn, items, *, max_workers=None, max_in_flight=None,
                       max_in_flight_bytes=None, size_fn=None):
    """``map(fn, items)`` on threads, for IO, hashing and RPC. A lazy iterator in input order.

    Consumption, order, errors and the inline run at ``max_workers=1`` are
    those of :func:`ordered_process_map`. An error that the caller keeps holds
    the frames of ``fn``, as any error does, but no other item, result or
    worker. ``max_workers`` defaults to the CPU affinity; an explicit value may
    exceed it, because these calls wait. Each item runs in a copy of the
    caller's context, inline too: it reads each ``ContextVar`` of the caller,
    and a value that it sets stays its own.

    ``size_fn(item)`` is the bytes that the item, its work and its result hold.
    ``max_in_flight_bytes`` bounds their sum from the submission of an item
    until the caller asks for the result after it. An item above the limit
    raises ``ValueError`` in its turn. While the sum is below the limit,
    ``items`` is read one item past the window, because its size is not known
    before: yield descriptors, and let ``fn`` make the buffers.
    """
    workers = _digest_verify_workers() if max_workers is None else _positive_io_int("max_workers", max_workers)
    window = 2 * workers if max_in_flight is None else _positive_io_int("max_in_flight", max_in_flight)
    limits = {}
    if (max_in_flight_bytes is None) != (size_fn is None):
        raise ValueError("max_in_flight_bytes and size_fn need each other")
    if size_fn is not None:
        limits = {"max_bytes": _positive_io_int("max_in_flight_bytes", max_in_flight_bytes), "size_fn": size_fn}
    make_pool = partial(ThreadPoolExecutor, min(workers, window), thread_name_prefix="pq-map")
    if max_workers == 1:
        make_pool, window = _InlineExecutor, 1
    return _ordered_map(items, partial(_start_threads, make_pool, fn), window=window, **limits)


class AsyncWriteError(RuntimeError):
    """A background write failed (``__cause__``). No write that was queued at that time ran."""


def _release_frames(error) -> None:
    """Move the traceback of an error to a note, and drop the frames (staged buffers) of its whole graph.

    A traceback also holds the closure of each function, which
    ``traceback.clear_frames`` does not clear, and the frame of the writer.
    """
    import traceback

    with suppress(Exception):
        error.add_note("".join(traceback.format_exception(error)))
    links, seen = [error], set()
    while links:
        link = links.pop()
        if link is None or id(link) in seen:
            continue
        seen.add(id(link))
        links += (link.__cause__, link.__context__)
        if isinstance(link, BaseExceptionGroup):
            links += link.exceptions
        with suppress(Exception):
            frames, link.__traceback__ = link.__traceback__, None
            traceback.clear_frames(frames)


class BoundedAsyncWriter:
    """Run writes in the background, started in submission order, within a count and a byte limit.

    ``submit(write, *args, nbytes=n)`` queues ``write(*args)`` and blocks while
    the queued and running writes would exceed ``max_pending`` or
    ``max_pending_bytes``. A write above the byte limit is admitted alone, when
    no other byte is pending. The writer owns the arguments from there: the
    caller must not change them, and the writer drops them before it returns
    the credit. ``write`` runs in a copy of the caller's context.

    The limit does not see a buffer that the caller makes before it submits.
    To count it, make it in ``write``, or under a reservation::

        with writer.reserve(n) as submit:
            submit(handle.write, to_host(tensor))

    With one worker (the default), a write starts after the one before it ends.
    More workers suit independent files.

    The first failure is final. Queued writes are dropped, not run, and each
    ``submit``, ``flush``, ``close`` and ``abort`` from then on raises
    :class:`AsyncWriteError`. The kept error holds no frame of the write: its
    traceback is a note. It still holds what its ``args`` hold. Only ``flush``
    or ``close`` without ``abort`` proves that the writes ran; neither one
    calls ``fsync``. A ``submit`` that raises has not queued its write.

    Use it as a context manager: a clean exit is ``close``, and an exception in
    the body is ``abort``. If a write also failed, ``AsyncWriteError`` leaves
    the block, with the exception of the body as its ``__context__``. ``write``
    must not call the writer.
    """

    def __init__(self, *, max_pending: int, max_pending_bytes: int, max_workers: int = 1, name: str = "pq-writer"):
        self._max_pending = _positive_io_int("max_pending", max_pending)
        self._max_bytes = _positive_io_int("max_pending_bytes", max_pending_bytes)
        self._pool = ThreadPoolExecutor(_positive_io_int("max_workers", max_workers), thread_name_prefix=name)
        self._cond = threading.Condition()
        self._queue: deque[tuple[list, int]] = deque()
        self._running = self._admitted = self._admitted_bytes = 0
        self._error: BaseException | None = None
        self._closed = False

    def __enter__(self) -> BoundedAsyncWriter:
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

    def submit(self, write: Callable, *args, nbytes: int) -> None:
        """Queue ``write(*args)``, which holds ``nbytes``. Block until it fits."""
        with self.reserve(nbytes) as submit:
            submit(write, *args)

    @contextmanager
    def reserve(self, nbytes: int):
        """Block until ``nbytes`` fit and hold them. Give the body a ``submit(write, *args)`` for its one write."""
        with self._cond:
            self._check()
            nbytes = _byte_size(nbytes)
            while self._admitted >= self._max_pending or (
                    self._admitted_bytes and self._admitted_bytes + nbytes > self._max_bytes):
                self._cond.wait()
                self._check()
            self._admitted += 1
            self._admitted_bytes += nbytes
        unused = [nbytes]

        def submit(write, *args):
            if not callable(write):
                raise TypeError(f"a write must be callable, not {write!r}")
            call = [partial(copy_context().run, write, *args)]
            with self._cond:
                self._check()
                if not unused:
                    raise RuntimeError("a reservation is for one write")
                # The pool holds only a wake-up, so a thread that cannot start leaves no write behind.
                self._pool.submit(self._run_next)
                self._queue.append((call, unused.pop()))

        try:
            yield submit
        finally:
            if unused:
                self._settle(unused.pop())

    def flush(self) -> None:
        """Wait for every submitted write, then raise the first failure."""
        with self._cond:
            while self._queue or self._running:
                self._cond.wait()
            self._check()

    def close(self) -> None:
        """Finish the queued writes, join the workers, then raise the first failure."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._pool.shutdown(wait=True)
        self._raise_error()

    def abort(self) -> None:
        """Drop the queued writes, then ``close``: a running write finishes, and a failure still raises."""
        with self._cond:
            self._closed = True
            self._drop_queue()
        self.close()

    def _raise_error(self) -> None:
        if self._error is not None:
            raise AsyncWriteError("a background write failed; no queued write ran after it") from self._error

    def _check(self) -> None:
        self._raise_error()
        if self._closed:
            raise RuntimeError("the background writer is closed")

    def _drop_queue(self) -> None:
        while self._queue:
            self._settle(self._queue.pop()[1])

    def _settle(self, nbytes: int) -> None:
        with self._cond:
            self._admitted -= 1
            self._admitted_bytes -= nbytes
            self._cond.notify_all()

    def _run_next(self) -> None:
        with self._cond:
            if not self._queue:
                return  # The write of this wake-up was dropped, or never accepted.
            call, nbytes = self._queue.popleft()
            self._running += 1
        try:
            call.pop()()
        except BaseException as exc:  # noqa: BLE001 -- raised at the caller
            with self._cond:  # First of all: a cleanup that fails must not hide the failure.
                if self._error is None:
                    self._error = exc
                else:  # With one worker there is no second failure. An error class can refuse a note.
                    with suppress(Exception):
                        self._error.add_note(f"another background write failed: {exc!r}")
                try:  # Before the queue returns its credit: that wakes a caller, which can read the error.
                    _release_frames(exc)
                finally:
                    self._drop_queue()
        finally:
            with self._cond:
                self._running -= 1
                self._settle(nbytes)


_LOG = logging.getLogger(__name__)
_ROTATIONAL_LOCK = threading.Lock()
_ROTATIONAL_CACHE: dict[tuple[str, str | int], bool] = {}
_FICLONE = 0x40049409
_FICLONE_FALLBACK_ERRNOS = frozenset({
    errno.EXDEV, errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM,
    errno.EBADF, errno.ENOTTY, errno.ETXTBSY, errno.EISDIR,
})
_COPY_CLONE_FALLBACK_ERRNOS = frozenset({
    errno.EXDEV, errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM,
})
_SENDFILE_FALLBACK_ERRNOS = frozenset({
    errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.EOVERFLOW,
})
_PSEUDO_FS_TYPES = frozenset({b"tmpfs", b"ramfs", b"proc", b"sysfs", b"devtmpfs"})
_ZFS_NON_DATA_SECTIONS = frozenset({"cache", "logs", "spares"})
_ZFS_BCLONE_PARAM = Path("/sys/module/zfs/parameters/zfs_bclone_enabled")
_MOUNT_OCTAL_ESCAPE = re.compile(rb"\\([0-3][0-7]{2})")


def _decode_mount_point(raw: bytes) -> str:
    return os.fsdecode(_MOUNT_OCTAL_ESCAPE.sub(lambda match: bytes([int(match[1], 8)]), raw))


def _block_device_rotational(maj: int, min_: int, sys_block_root: Path) -> bool | None:
    node = sys_block_root / f"{maj}:{min_}"
    for candidate in (node / "queue" / "rotational", node.resolve().parent / "queue" / "rotational"):
        try:
            text = candidate.read_text(encoding="ascii").strip()
        except OSError:
            continue
        if text in ("0", "1"):
            return text == "1"
    return None


def _mountinfo_fs_and_source(path: Path, st_dev: int, mountinfo_path: Path) -> tuple[bytes, bytes] | None:
    try:
        raw = mountinfo_path.read_bytes()
    except OSError:
        return None
    dev_field = f"{os.major(st_dev)}:{os.minor(st_dev)}".encode()
    target = os.path.abspath(path)
    best_by_point: tuple[int, bytes, bytes] | None = None
    for row in raw.split(b"\n"):
        if not row:
            continue
        fields = row.split(b" ")
        if b"-" not in fields:
            continue
        sep = fields.index(b"-")
        if sep < 6 or len(fields) < sep + 3:
            continue
        fstype, source = fields[sep + 1], fields[sep + 2]
        if fields[2] == dev_field:
            return fstype, source
        point = _decode_mount_point(fields[4])
        if target == point or target.startswith(point.rstrip("/") + "/"):
            if best_by_point is None or len(point) > best_by_point[0]:
                best_by_point = (len(point), fstype, source)
    return None if best_by_point is None else (best_by_point[1], best_by_point[2])


def _zfs_pool_rotational(pool: str, sys_block_root: Path, zpool_runner=None) -> bool | None:
    """Return ``True``/``False`` when the pool vdevs were inspected, or ``None`` if probing failed."""
    try:
        if zpool_runner is not None:
            output = zpool_runner(pool)
        else:
            proc = subprocess.run(
                ["zpool", "list", "-v", "-H", "-P", pool],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if proc.returncode != 0:
                return None
            output = proc.stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line for line in output.splitlines() if line.strip()]
    if not lines:
        return None
    section = "data"
    saw_vdev = False
    for line in lines[1:]:
        if not line[0].isspace():
            section = line.split()[0]
            continue
        if section in _ZFS_NON_DATA_SECTIONS:
            continue
        token = line.strip().split()[0]
        if not token.startswith("/"):
            continue
        try:
            dev_stat = os.stat(token)
        except OSError:
            continue
        if not stat.S_ISBLK(dev_stat.st_mode):
            continue
        rot = _block_device_rotational(os.major(dev_stat.st_rdev), os.minor(dev_stat.st_rdev), sys_block_root)
        if rot is True:
            return True
        if rot is False:
            saw_vdev = True
    return False if saw_vdev else None


def _existing_ancestor(path: str | os.PathLike) -> Path:
    existing = Path(os.path.abspath(path))
    while not existing.exists() and existing.parent != existing:
        existing = existing.parent
    return existing


def _classify_storage(
    path: str | os.PathLike,
    *,
    sys_block_root: str | os.PathLike = "/sys/dev/block",
    mountinfo_path: str | os.PathLike = "/proc/self/mountinfo",
    zpool_runner: Callable[[str], str] | None = None,
) -> tuple[tuple[str, str | int] | None, bool, bool]:
    """Return ``(device_key, is_rotational, definitive)`` for ``path``.

    ZFS datasets on the same pool share ``("zfs", pool_name)`` so multiple datasets backed by the
    same spinning vdevs share one concurrency cap. Transient probe failures return
    ``definitive=False`` so they are not cached as non-rotational for the rest of the process.
    """
    existing = _existing_ancestor(path)
    try:
        st = os.stat(existing)
    except OSError:
        return None, False, False
    maj, min_ = os.major(st.st_dev), os.minor(st.st_dev)
    use_cache = (sys_block_root == "/sys/dev/block" and mountinfo_path == "/proc/self/mountinfo"
                 and zpool_runner is None)
    mount_entry = None
    if maj > 0:
        key: tuple[str, str | int] = ("dev", st.st_dev)
    else:
        mount_entry = _mountinfo_fs_and_source(existing, st.st_dev, Path(mountinfo_path))
        if mount_entry is not None and mount_entry[0] == b"zfs":
            pool = os.fsdecode(mount_entry[1]).split("/", 1)[0]
            key = ("zfs", pool)
        else:
            key = ("dev", st.st_dev)
    if use_cache:
        with _ROTATIONAL_LOCK:
            cached = _ROTATIONAL_CACHE.get(key)
        if cached is not None:
            return key, cached, True
    sys_block = Path(sys_block_root)
    result: bool | None
    if maj > 0:
        result = _block_device_rotational(maj, min_, sys_block)
    elif mount_entry is None:
        result = None
    elif mount_entry[0] in _PSEUDO_FS_TYPES:
        result = False
    elif mount_entry[0] == b"zfs":
        result = _zfs_pool_rotational(str(key[1]), sys_block, zpool_runner=zpool_runner)
    else:
        result = False
    if result is None:
        _LOG.warning("rotational storage probe inconclusive for %s (key=%s); leaving uncached", existing, key)
        return key, False, False
    if use_cache:
        with _ROTATIONAL_LOCK:
            _ROTATIONAL_CACHE[key] = result
        _LOG.debug("storage classification %s -> rotational=%s", key, result)
    return key, result, True


def storage_device_key(
    path: str | os.PathLike,
    *,
    _mountinfo_path: str | os.PathLike = "/proc/self/mountinfo",
) -> tuple[str, str | int] | None:
    """Return the physical concurrency-domain key for ``path`` (ZFS pool name or ``st_dev``)."""
    existing = _existing_ancestor(path)
    try:
        st = os.stat(existing)
    except OSError:
        return None
    if os.major(st.st_dev) > 0:
        return ("dev", st.st_dev)
    entry = _mountinfo_fs_and_source(existing, st.st_dev, Path(_mountinfo_path))
    if entry is not None and entry[0] == b"zfs":
        return ("zfs", os.fsdecode(entry[1]).split("/", 1)[0])
    return ("dev", st.st_dev)


def is_rotational_storage(
    path: str | os.PathLike,
    *,
    _sys_block_root: str | os.PathLike = "/sys/dev/block",
    _mountinfo_path: str | os.PathLike = "/proc/self/mountinfo",
    _zpool_runner: Callable[[str], str] | None = None,
) -> bool:
    """Detect whether ``path`` is backed by rotational storage (block device or ZFS data vdev).

    Fails safe to ``False`` on pseudo-filesystems, NVMe/SSD, remote mounts, or platforms without sysfs,
    without permanently caching failed/timed-out probes.
    """
    _, rotational, _ = _classify_storage(
        path,
        sys_block_root=_sys_block_root,
        mountinfo_path=_mountinfo_path,
        zpool_runner=_zpool_runner,
    )
    return rotational


class DiskStreamGate:
    """Per-storage-domain concurrency cap for bulk sequential streams on rotational storage.

    Non-rotational devices (NVMe, SSD, tmpfs, RDMA) return ``nullcontext()``. All ZFS datasets on
    the same rotational pool share one ``BoundedSemaphore(rotational_limit)`` keyed by pool name,
    so callers hold one slot per sequential file stream without 8-way disk seek thrashing.
    """

    def __init__(
        self,
        *,
        rotational_limit: int = 2,
        is_rotational: Callable[[str | os.PathLike], bool] | None = None,
        device_key: Callable[[str | os.PathLike], tuple[str, str | int] | None] = storage_device_key,
    ):
        self._limit = _positive_io_int("rotational_limit", rotational_limit)
        self._is_rotational = is_rotational
        self._device_key = device_key
        self._lock = threading.Lock()
        self._gates: dict[tuple[str, str | int], threading.BoundedSemaphore | None] = {}

    def _semaphore_for(self, path: str | os.PathLike) -> tuple[tuple[str, str | int], threading.BoundedSemaphore] | None:
        if self._is_rotational is None and self._device_key is storage_device_key:
            key, rotational, definitive = _classify_storage(path)
            if key is None:
                return None
            with self._lock:
                if key not in self._gates:
                    if not definitive:
                        return None
                    self._gates[key] = threading.BoundedSemaphore(self._limit) if rotational else None
                sem = self._gates[key]
            return None if sem is None else (key, sem)
        existing = _existing_ancestor(path)
        key = self._device_key(existing)
        if key is None:
            return None
        with self._lock:
            if key not in self._gates:
                rot = self._is_rotational(existing) if self._is_rotational is not None else is_rotational_storage(existing)
                self._gates[key] = threading.BoundedSemaphore(self._limit) if rot else None
            sem = self._gates[key]
        return None if sem is None else (key, sem)

    def for_path(self, path: str | os.PathLike):
        resolved = self._semaphore_for(path)
        return nullcontext() if resolved is None else resolved[1]

    @contextmanager
    def for_paths(self, *paths: str | os.PathLike):
        """Acquire each distinct rotational gate once in canonical key order (deadlock-free)."""
        needed: dict[tuple[str, str | int], threading.BoundedSemaphore] = {}
        for path in paths:
            resolved = self._semaphore_for(path)
            if resolved is not None:
                needed[resolved[0]] = resolved[1]
        if not needed:
            yield
            return
        with ExitStack() as stack:
            for key in sorted(needed, key=lambda item: (item[0], str(item[1]))):
                stack.enter_context(needed[key])
            yield


def drop_page_cache(fd: int, offset: int = 0, length: int = 0) -> None:
    """Advise the kernel that pages in ``[offset, offset + length)`` will not be needed again.

    On Linux page-cache filesystems (ext4, XFS, tmpfs) this prevents cold sequential scans from
    polluting the page cache; OpenZFS uses ARC rather than the Linux page cache and ignores it.
    """
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    with suppress(OSError):
        fadvise(fd, offset, length, dontneed)


def _pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        count = os.pwrite(fd, view[written:], offset + written)
        if count <= 0:
            raise OSError("short file write")
        written += count


def _zfs_bclone_confirmed(
    src_path: str | os.PathLike | None,
    dst_path: str | os.PathLike | None,
    *,
    mountinfo_path: str | os.PathLike = "/proc/self/mountinfo",
    bclone_param: Path = _ZFS_BCLONE_PARAM,
) -> bool:
    if src_path is None or dst_path is None:
        return False
    try:
        if bclone_param.read_text(encoding="ascii").strip() != "1":
            return False
    except OSError:
        return False
    src_key = storage_device_key(src_path, _mountinfo_path=mountinfo_path)
    dst_key = storage_device_key(dst_path, _mountinfo_path=mountinfo_path)
    return src_key is not None and src_key[0] == "zfs" and src_key == dst_key


def clone_or_copy_file(
    src_fd: int,
    dst_fd: int,
    size: int,
    *,
    src_path: str | os.PathLike | None = None,
    dst_path: str | os.PathLike | None = None,
    chunk_bytes: int = 16 << 20,
    _mountinfo_path: str | os.PathLike = "/proc/self/mountinfo",
    _zfs_bclone_param: Path = _ZFS_BCLONE_PARAM,
) -> str:
    """Copy ``size`` bytes from ``src_fd`` to ``dst_fd`` as an independent inode.

    Returns ``"clone"`` ONLY when zero-copy block sharing is positively confirmed — either via an
    explicit ``FICLONE`` ioctl (XFS/Btrfs) or via ``os.copy_file_range`` between two files on the
    same ZFS pool with ``zfs_bclone_enabled == 1``. Otherwise returns ``"copy"`` after transferring
    via ``copy_file_range``, ``sendfile``, or chunked ``pread``/``pwrite``.
    """
    if size < 0:
        raise ValueError(f"size must be non-negative, got {size}")
    if size == 0:
        return "copy"
    if fcntl is not None:
        try:
            src_stat, dst_stat = os.fstat(src_fd), os.fstat(dst_fd)
            if stat.S_ISREG(src_stat.st_mode) and src_stat.st_size == size and dst_stat.st_size == 0:
                fcntl.ioctl(dst_fd, _FICLONE, src_fd)
                return "clone"
        except OSError as exc:
            if exc.errno not in _FICLONE_FALLBACK_ERRNOS:
                raise
    copy_range = getattr(os, "copy_file_range", None)
    sendfile = getattr(os, "sendfile", None)
    done, used_copy_range = 0, copy_range is not None
    max_step = 1 << 30
    while done < size:
        remaining = size - done
        if copy_range is not None:
            try:
                count = copy_range(src_fd, dst_fd, min(max_step, remaining), done, done)
            except OSError as exc:
                if exc.errno not in _COPY_CLONE_FALLBACK_ERRNOS:
                    raise
                copy_range = None
                used_copy_range = False
                os.lseek(dst_fd, done, os.SEEK_SET)
                continue
            if count <= 0:
                raise ValueError("short file copy")
            done += count
            continue
        if sendfile is not None:
            try:
                count = sendfile(dst_fd, src_fd, done, min(max_step, remaining))
            except OSError as exc:
                if exc.errno not in _SENDFILE_FALLBACK_ERRNOS:
                    raise
                sendfile = None
                continue
            if count <= 0:
                raise ValueError("short file copy")
            done += count
            continue
        chunk = os.pread(src_fd, min(chunk_bytes, remaining), done)
        if not chunk:
            raise ValueError("short file copy")
        _pwrite_all(dst_fd, chunk, done)
        done += len(chunk)
    if used_copy_range and _zfs_bclone_confirmed(
        src_path, dst_path, mountinfo_path=_mountinfo_path, bclone_param=_zfs_bclone_param,
    ):
        return "clone"
    return "copy"


class _PendingHashUpdate:
    """In-flight handle returned by :meth:`HashGroup.start_update`; always joins every accepted future."""

    def __init__(self, futures: list[Future]):
        self._futures = futures

    def wait(self) -> None:
        if not self._futures:
            return
        futures, self._futures = self._futures, []
        first_err: BaseException | None = None
        for future in futures:
            try:
                future.result()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err


class HashGroup:
    """Bounded worker pool that runs independent SHA-256 updates over one buffer in parallel.

    Supports both synchronous ``update(hashers, buf)`` (first hasher on calling thread, rest on
    pool threads) and 1-chunk pipelined ``start_update(hashers, buf)`` (all hashers on pool threads
    so the calling stream can issue its next sequential ``pread`` while the previous chunk hashes).
    Every accepted future is joined on every normal or exceptional exit.
    """

    def __init__(self, *, max_workers: int = 2, parallel_threshold: int = 1 << 20):
        if type(max_workers) is not int or max_workers < 0:
            raise ValueError(f"max_workers must be a non-negative integer, got {max_workers!r}")
        self._threshold = _positive_io_int("parallel_threshold", parallel_threshold)
        self._pool = ThreadPoolExecutor(max_workers, thread_name_prefix="pq-hash") if max_workers > 0 else None

    def __enter__(self) -> HashGroup:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def _submit_all(self, hashers: list[Any], buf: bytes | memoryview) -> list[Future]:
        assert self._pool is not None
        futures: list[Future] = []
        try:
            for hasher in hashers:
                futures.append(submit_tracked(self._pool, hasher.update, buf))
        except BaseException as exc:
            for future in futures:
                with suppress(BaseException):
                    future.result()
            raise exc
        return futures

    def start_update(self, hashers: Iterable[Any], buf: bytes | memoryview) -> _PendingHashUpdate:
        """Start updating ``hashers`` with immutable ``buf``, returning a handle that must be awaited before touching those hashers again."""
        active = [h for h in hashers if h is not None]
        if not active:
            return _PendingHashUpdate([])
        if self._pool is None or len(buf) < self._threshold:
            for hasher in active:
                hasher.update(buf)
            return _PendingHashUpdate([])
        return _PendingHashUpdate(self._submit_all(active, buf))

    def update(self, hashers: Iterable[Any], buf: bytes | memoryview) -> None:
        active = [h for h in hashers if h is not None]
        if not active:
            return
        if len(active) == 1 or self._pool is None or len(buf) < self._threshold:
            for hasher in active:
                hasher.update(buf)
            return
        futures = self._submit_all(active[1:], buf)
        first_err: BaseException | None = None
        try:
            active[0].update(buf)
        except BaseException as exc:
            first_err = exc
        finally:
            for future in futures:
                try:
                    future.result()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
        if first_err is not None:
            raise first_err


class HashPipeline:
    """One-chunk double-buffered hasher helper enforcing strict per-hasher ordering and clean exit joins."""

    def __init__(self, group: HashGroup | None):
        self._group = group
        self._pending: _PendingHashUpdate | None = None

    def __enter__(self) -> HashPipeline:
        return self

    def __exit__(self, exc_type, _exc_val, _exc_tb) -> None:
        if exc_type is None:
            self.sync()
        else:
            with suppress(BaseException):
                self.sync()

    def sync(self) -> None:
        if self._pending is not None:
            pending, self._pending = self._pending, None
            pending.wait()

    def submit(self, hashers: Iterable[Any], buf: bytes | memoryview) -> None:
        self.sync()
        if self._group is not None:
            self._pending = self._group.start_update(hashers, buf)
            return
        for hasher in hashers:
            if hasher is not None:
                hasher.update(buf)
