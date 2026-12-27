"""Read checkpoint entries and restore their exact activation references."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
import json
import os
from pathlib import Path

from .digests import DIRECT_ASCII_STRICT, IncrementalSha256
from .exact_activation_contract import EXACT_ACTIVATION_SCHEMA, ExactActivationReference


class AdjointIdentityRefused(RuntimeError):
    """A plan/prepared digest or binding mismatch, before anything runs."""


def checkpoint_directory(space: str | os.PathLike, boundary: int) -> Path:
    return Path(space) / "checkpoints" / f"boundary-{int(boundary):03d}"


def exact_entry_record(reference) -> dict:
    """The JSON-safe record of one exact entry, for receipts and manifests.

    Carries the writer's full metadata identity: the verified reader compares
    the entry's embedded metadata against the reference byte for byte, so a
    record that cannot rebuild that reference cannot be read back.
    """
    metadata = json.loads(reference.metadata_json)
    return {
        "name": reference.name,
        "path": reference.path,
        "sha256": reference.sha256,
        "tensor_bytes": int(reference.tensor_bytes),
        "file_bytes": int(reference.file_bytes),
        "shape": [int(dim) for dim in reference.shape],
        "dtype": str(reference.dtype),
        "metadata": {
            "schema": metadata.get("schema", EXACT_ACTIVATION_SCHEMA),
            "identity": metadata["identity"],
            "shape": metadata["shape"],
            "dtype": metadata["dtype"],
            "tensor_bytes": metadata["tensor_bytes"],
        },
    }


def reference_from_record(record: dict):
    """Rebuild the immutable reference a record stands for."""
    metadata = record["metadata"]
    return ExactActivationReference(
        path=str(record["path"]),
        name=str(record["name"]),
        metadata_json=DIRECT_ASCII_STRICT.text(metadata),
        shape=tuple(int(dim) for dim in record["shape"]),
        dtype=str(record["dtype"]),
        tensor_bytes=int(record["tensor_bytes"]),
        file_bytes=int(record["file_bytes"]),
        sha256=str(record["sha256"]),
    )


def read_exact_entry_tensors(records, *, expected_session) -> dict:
    """Read whole exact entries back, digest-verified, name -> CPU tensor.

    Uses the activation owner's verified window reader (hash-then-load in one
    pass), sized to the caller's entry list. Checkpoint restoration passes one
    entry at a time so no read window owns the complete cotangent plane.
    """
    from .perturbed_x_cache import prefetch_exact_activation_cache_entries

    tensors = {}
    records = tuple(records)
    if not records:
        return tensors
    total = sum(int(record["tensor_bytes"]) for record in records)
    references = [reference_from_record(record) for record in records]
    with prefetch_exact_activation_cache_entries(
        references, max_tensor_bytes=total, expected_session=expected_session, durable=False) as window:
        for reference in references:
            tensors[reference.name] = window.get(reference)
    return tensors


def exact_entry_windows(records, *, max_resident_bytes):
    """``(windows, read_ahead)``: ``records`` split in order under a budget.

    ``max_resident_bytes`` bounds the tensor bytes a stream of these
    records holds at once. When it fits two of the largest entry, the
    stream holds two windows -- the one its consumer is taking and the one
    being read -- so each window is at most half of it. When it fits one
    entry but not two, one window is held at a time and nothing is read
    ahead. ``None`` is one entry per window with nothing read ahead: the
    read every caller made before a budget was passed. A budget under one
    entry refuses; it is never shrunk to fit.
    """
    records = tuple(records)
    if not records:
        return [], False
    if max_resident_bytes is None:
        return [[record] for record in records], False
    if type(max_resident_bytes) is not int or max_resident_bytes <= 0:
        raise ValueError("an exact entry stream needs a positive resident byte budget")
    largest = max(int(record["tensor_bytes"]) for record in records)
    if largest > max_resident_bytes:
        raise RuntimeError(
            f"an exact entry of {largest} tensor bytes exceeds the stream's "
            f"resident budget of {max_resident_bytes} bytes")
    read_ahead = max_resident_bytes >= 2 * largest
    limit = max_resident_bytes // 2 if read_ahead else max_resident_bytes
    windows, window, held = [], [], 0
    for record in records:
        size = int(record["tensor_bytes"])
        if window and held + size > limit:
            windows.append(window)
            window, held = [], 0
        window.append(record)
        held += size
    windows.append(window)
    return windows, read_ahead


def _await_checkpoint_entries(entries):
    """Check this window's immutable coverage once before opening its entries."""
    from .staged_tier_policy import policy_is_active
    if not entries or not policy_is_active():
        return None
    from .residency_map import residency_resolver
    from .residency_shard_reader import await_staged_spans
    resolver = residency_resolver()
    if resolver is None:
        return None  # The strict reader supplies its existing missing-context refusal.
    return await_staged_spans(
        resolver, [(entry["path"], 0, entry["file_bytes"], entry["file_bytes"])
                   for entry in entries])


def stream_exact_entry_tensors(records, *, expected_session, max_resident_bytes=None,
                               residency_check=None):
    """Yield ``(record, tensor)`` for every record, in order, window by window.

    The streaming form of :func:`read_exact_entry_tensors` for a whole
    plane (PQ #1142). :func:`exact_entry_windows` splits the records under
    ``max_resident_bytes``. Each window is awaited as one set of spans,
    leased as one group and read on the exact-read pool, and every entry is
    verified before any of the window is yielded. While the consumer takes
    one window, the next is awaited and read on one background thread, so
    the stream never holds more than two windows.

    ``residency_check(delta)`` is charged for a window's tensor bytes on
    the consumer's thread before its read starts, and released once the
    consumer has taken all of it, or on any exit. A refused read raises
    when the consumer reaches that window, after every earlier window has
    been yielded; a lease refusal keeps its kind.

    Close the generator (``contextlib.closing``) when the consumer may stop
    early: closing waits for a read in flight and releases its charge.

    Each window checks immutable coverage once before its verified reads.
    """
    windows, read_ahead = exact_entry_windows(records, max_resident_bytes=max_resident_bytes)
    if not windows:
        return
    def read(window):
        _await_checkpoint_entries(window)
        return read_exact_entry_tensors(window, expected_session=expected_session)

    held = []  # (charge, future or tensors), oldest first

    def start(window):
        charge = sum(int(record["tensor_bytes"]) for record in window)
        if residency_check is not None:
            residency_check(charge)
        held.append([charge, None])
        held[-1][1] = (reader.submit(read, window) if reader is not None
                       else read(window))

    def release(slot):
        held.remove(slot)
        if residency_check is not None:
            residency_check(-slot[0])

    reader = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="exactstream")
              if read_ahead and len(windows) > 1 else None)
    try:
        start(windows[0])
        for index, window in enumerate(windows):
            slot = held[0]
            tensors = slot[1].result() if reader is not None else slot[1]
            slot[1] = None
            if index + 1 < len(windows) and reader is not None:
                start(windows[index + 1])
            for record in window:
                yield record, tensors.pop(record["name"])
            del tensors
            release(slot)
            if index + 1 < len(windows) and reader is None:
                start(windows[index + 1])
    finally:
        # A read in flight still holds pins and bytes: let it finish (its
        # own exit releases the pins), then drop it and its charge.
        for slot in list(held):
            if reader is not None and slot[1] is not None:
                slot[1].cancel()
                wait_futures([slot[1]])
            slot[1] = None
            release(slot)
        if reader is not None:
            reader.shutdown(wait=True)


def adjoint_space(output_root: str | Path) -> Path:
    return Path(output_root).resolve() / "stage-a-adjoint"


def boundary_entry_directory(space: str | Path) -> Path:
    return Path(space).resolve() / "exact-boundaries"


def tensor_payload_sha256(tensor, *, chunk_bytes: int = 1 << 26) -> str:
    """sha256 of a tensor's contiguous payload bytes, dtype and shape aside.

    The bytes are copied to the host ``chunk_bytes`` at a time, so hashing a
    device tensor holds one chunk beside it, not a second copy of it.
    """
    import torch

    data = tensor.detach().contiguous().reshape(-1)
    digest = IncrementalSha256()
    step = max(1, int(chunk_bytes) // max(data.element_size(), 1))
    for start in range(0, data.numel(), step):
        digest.update(data[start:start + step].to("cpu").view(torch.uint8).numpy())
    return digest.hexdigest()
