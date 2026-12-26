"""Pure sample-range partitioning and ordered I/O-pool map helpers for Stage A and cache paths."""
from __future__ import annotations

import re
import threading

BOUNDARY_PARTITION_RANGE_SCHEMA = "prismaquant.boundary_partition_range.v1"
_RANGE = re.compile(r"samples-(\d{6,})-(\d{6,})")


class ChainSplitRefused(RuntimeError):
    """The split cannot run or join without losing or corrupting bytes."""


def range_name(start: int, stop: int) -> str:
    return f"samples-{int(start):06d}-{int(stop):06d}"


def plan_boundary_partition_ranges(*, n_partitions, n_ranges):
    """Split P calibration partitions into N contiguous disjoint ranges.

    A joint AURA boundary capture is data-parallel over calibration
    partitions: each entry is written under its own exact ``(batch,
    boundary)`` coordinates as an independent file, and no range reads
    another's (PQ #738). This function only *names* the quanta -- it
    schedules nothing, owns no bytes and builds no dispatcher. Execution,
    placement and balancing stay in flux_jobs: one campaign row per range
    produces that range's entries, and :func:`verify_boundary_partition_coverage`
    checks the union before anything downstream reads it as one capture.
    """
    if type(n_partitions) is not int or n_partitions <= 0:
        raise ValueError("boundary partition ranges require a positive partition count")
    if type(n_ranges) is not int or not 1 <= n_ranges <= n_partitions:
        raise ValueError("boundary partition ranges require 1 <= n_ranges <= n_partitions")
    base, extra = divmod(n_partitions, n_ranges)
    ranges, start = [], 0
    for index in range(n_ranges):
        width = base + (1 if index < extra else 0)
        ranges.append({
            "schema": BOUNDARY_PARTITION_RANGE_SCHEMA,
            "range_index": index,
            "n_ranges": n_ranges,
            "n_partitions": n_partitions,
            "partition_start": start,
            "partition_end": start + width,
            "partitions": width,
        })
        start += width
    return ranges


def verify_boundary_partition_coverage(ranges, *, n_partitions):
    """Refuse a range set whose union is not exactly ``[0, n_partitions)``.

    Gaps would silently drop calibration partitions from the merged capture;
    overlaps would let two rows publish one entry. Both refuse here, before
    the merge, rather than inside it.
    """
    if type(n_partitions) is not int or n_partitions <= 0:
        raise ValueError("boundary partition coverage requires a positive partition count")
    items = list(ranges)
    if not items:
        raise ValueError("boundary partition coverage requires at least one range")
    seen = set()
    for entry in items:
        if not isinstance(entry, dict) or entry.get("schema") != BOUNDARY_PARTITION_RANGE_SCHEMA:
            raise ValueError("boundary partition range has an unknown schema")
        for key in ("range_index", "n_ranges", "n_partitions",
                    "partition_start", "partition_end", "partitions"):
            if key not in entry:
                raise ValueError(f"boundary partition range is missing {key}")
        if entry["n_partitions"] != n_partitions or entry["n_ranges"] != len(items):
            raise ValueError("boundary partition range disagrees with its coverage set")
        start, end = entry["partition_start"], entry["partition_end"]
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= n_partitions):
            raise ValueError("boundary partition range has out-of-scope coordinates")
        if end - start != entry["partitions"]:
            raise ValueError("boundary partition range width disagrees with its coordinates")
        if entry["range_index"] in seen:
            raise ValueError("boundary partition range index repeats")
        seen.add(entry["range_index"])
    covered = sorted((entry["partition_start"], entry["partition_end"]) for entry in items)
    cursor = 0
    for start, end in covered:
        if start != cursor:
            raise ValueError("boundary partition ranges leave a gap or overlap")
        cursor = end
    if cursor != n_partitions:
        raise ValueError("boundary partition ranges under-cover the partitions")
    return sorted(items, key=lambda entry: entry["range_index"])


def parse_ranges(text) -> list[list[int]]:
    """``S:E,S:E,...`` from the command line."""
    ranges = []
    for part in str(text).split(","):
        pieces = part.split(":")
        if len(pieces) != 2 or not all(piece.isdigit() for piece in pieces):
            raise ChainSplitRefused(f"a sample range is START:STOP, not {part!r}")
        ranges.append([int(pieces[0]), int(pieces[1])])
    return ranges


def even_ranges(n_batches: int, group_size: int, quanta: int) -> list[list[int]]:
    """``quanta`` contiguous ranges of whole read windows, as even as they go.

    The partition planner (``plan_boundary_partition_ranges``) cuts the run's
    read windows; each window range is then its samples, the last one stopping
    at the last sample. The chain split and the forward split
    (``stage_a_forward_split``) both cut their quanta here.
    """
    groups = -(-int(n_batches) // int(group_size))
    if not 1 <= int(quanta) <= groups:
        raise ChainSplitRefused(
            f"{quanta} quanta cannot each hold whole windows of {group_size} among "
            f"{n_batches} samples ({groups} windows)")
    return [[entry["partition_start"] * int(group_size),
             min(entry["partition_end"] * int(group_size), int(n_batches))]
            for entry in plan_boundary_partition_ranges(n_partitions=groups,
                                                        n_ranges=int(quanta))]


def partition_ranges(ranges, *, n_batches: int) -> list[dict]:
    """Sample ranges as the partition planner's range records, in sample order.

    A calibration partition is one batch of the run's plane, so a sample
    range is a partition range; the records are what
    ``verify_boundary_partition_coverage`` checks.
    """
    ordered = sorted(tuple(int(value) for value in pair) for pair in ranges)
    return [{"schema": BOUNDARY_PARTITION_RANGE_SCHEMA, "range_index": index,
             "n_ranges": len(ordered), "n_partitions": int(n_batches),
             "partition_start": start, "partition_end": stop, "partitions": stop - start}
            for index, (start, stop) in enumerate(ordered)]


def require_whole_plane(ranges, *, n_batches: int) -> None:
    """The ranges tile ``0 .. n_batches``: no gap, no overlap, no sample outside."""
    try:
        verify_boundary_partition_coverage(partition_ranges(ranges, n_batches=n_batches),
                                           n_partitions=int(n_batches))
    except ValueError as exc:
        raise ChainSplitRefused(
            f"the ranges {[list(pair) for pair in ranges]} do not tile the run's "
            f"{n_batches} samples: {exc}") from exc


def check_ranges(ranges, *, n_batches: int, group_size: int, where: str) -> None:
    """Ranges are disjoint and whole read windows of the run.

    A range starts on a window boundary and ends on one, or at the last
    sample: a quantum then groups batches (``chain_batch_size``) and fused
    windows exactly as the single owner does, and every produced-output
    group it writes is its own.
    """
    previous = 0
    for start, stop in sorted(tuple(pair) for pair in ranges):
        if not 0 <= start < stop <= n_batches:
            raise ChainSplitRefused(
                f"{where} range {start}:{stop} is not inside the run's {n_batches} samples")
        if start % group_size or (stop % group_size and stop != n_batches):
            raise ChainSplitRefused(
                f"{where} range {start}:{stop} is not whole read windows of {group_size} "
                "samples")
        if start < previous:
            raise ChainSplitRefused(f"{where} ranges overlap at {start}")
        previous = stop


def map_in_order(function, items) -> list:
    """``[function(item), ...]``, the items together on the process's one I/O pool.

    The results and the first refusal are the serial loop's: they are read in
    item order, and a refusal cancels and joins the items behind it. A call
    from one of the pool's own threads is the serial loop: that pool cannot
    wait for itself.
    """
    from concurrent.futures import wait
    from .io_engine import ENGINE, submit_tracked

    if threading.current_thread().name.startswith("pq-io"):
        return [function(item) for item in items]
    futures = []
    try:
        for item in items:
            futures.append(submit_tracked(ENGINE, function, item))
        return [future.result() for future in futures]
    finally:
        wait([future for future in futures if not future.cancel()])
