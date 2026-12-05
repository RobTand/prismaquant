"""Read declared extents into owned buffers under native staged windows.

Canonical sources are never opened by this reader. Every whole-entry read
checks its declared digest, object bounds and descriptor identity.
"""
from __future__ import annotations

import os
from contextlib import ExitStack
from pathlib import Path


class BoundReadLimitExceeded(ValueError):
    """A bound input cannot fit the caller's explicit byte limit."""


def require_staged_span_digest(raw, expected):
    from .digests import bytes_sha256hex
    from .staged_lease import LeaseRefused

    if bytes_sha256hex(raw) != expected:
        raise LeaseRefused("staged extent content digest mismatch", kind="integrity")


def index_verified_staged_extent(read, start, end, spans, expected):
    from .digests import indexed_extent_sha256
    from .staged_lease import LeaseRefused

    try:
        digest, index = indexed_extent_sha256(read, start, end, spans)
    except ValueError as error:
        raise LeaseRefused(str(error), kind="integrity") from error
    if digest != expected:
        raise LeaseRefused("staged extent content digest mismatch", kind="integrity")
    return index


def _verified_source_metadata_bytes(path: Path, *, label: str) -> tuple[bytes, str]:
    """Return staged metadata and its verified declared digest under one lease."""
    from .staged_tier_policy import refuse_pool_bulk_read
    from .digests import bytes_sha256hex
    from .residency_map import residency_resolver

    resolver = residency_resolver()
    if resolver is None:
        raise refuse_pool_bulk_read(str(path), "metadata-readset-not-staged")
    staged = resolver.staged_read(path)
    if staged is None:
        raise refuse_pool_bulk_read(str(path), "metadata-readset-not-staged")
    expected = staged.get("sha256")
    if not isinstance(expected, str) or not expected:
        raise refuse_pool_bulk_read(str(path), "metadata-digest-not-declared")
    raw = read_staged_entry(resolver, path, staged, label=label)
    if bytes_sha256hex(raw) != expected:
        raise refuse_pool_bulk_read(str(path), "metadata-digest-mismatch")
    return raw, expected


def read_staged_source_metadata_bytes(path: Path, *, label: str) -> bytes:
    """Deliver verified declared metadata bytes; never select a pool fallback."""
    raw, _digest = _verified_source_metadata_bytes(path, label=label)
    return raw


def read_source_metadata_text(path: Path, *, label: str,
                              encoding: str | None = None) -> str:
    """Read metadata at its canonical path through the active read contract.

    With no tier policy, retain the legacy text decoder. Under a policy,
    the bound whole-file entry supplies the declared digest and the existing
    lease reader supplies its bytes; metadata never falls back to the pool.
    This does not authenticate an unbound caller or change source paths.
    """
    from .staged_tier_policy import active_policy

    path = Path(path)
    if active_policy() is None:
        from .checkpoint_read_scope import bound_checkpoint_for

        owner = bound_checkpoint_for(path)
        if owner is None or path.name not in owner.metadata:
            return path.read_text(encoding=encoding)
        raw = owner.metadata[path.name]
    else:
        raw, _ = _verified_source_metadata_bytes(path, label=label)
    # TextIOWrapper preserves Path.read_text's universal-newline behavior.
    import io

    with io.TextIOWrapper(io.BytesIO(raw), encoding=encoding) as handle:
        return handle.read()


def read_source_metadata_sha256(path: Path, *, label: str,
                                block_size: int) -> str:
    """Hash raw metadata bytes through the active source read contract.

    An inactive policy retains the caller's legacy streaming block size.
    Active reads share the whole-file lease and digest verification with
    text metadata, but never decode or normalize those bytes.
    """
    from .staged_tier_policy import active_policy

    path = Path(path)
    if active_policy() is None:
        from .digests import file_sha256hex

        return file_sha256hex(path, block_size=block_size)
    _, digest = _verified_source_metadata_bytes(path, label=label)
    return digest


def hash_staged_source_file(path, expected_sha256, size, resource_check):
    """Verify a whole staged source file with bounded reads."""
    from .digests import SOURCE_HASH_BLOCK_BYTES, chunks_sha256hex
    from .file_identity import file_stat_signature
    from .residency_map import StagedReadRefused, residency_resolver
    from .staged_lease import LeaseRefused, acquire_entry_window
    from .staged_tier_policy import refuse_pool_bulk_read

    resolver = residency_resolver()
    try:
        entry = None if resolver is None else resolver.staged_read(path, expected_sha256=expected_sha256)
    except StagedReadRefused as error:
        raise refuse_pool_bulk_read(str(path), str(error)) from error
    if entry is None or entry['bytes'] != size:
        raise refuse_pool_bulk_read(str(path), 'whole-source-not-staged')
    window, key = acquire_entry_window(resolver, path, entry)
    with window:
        fd, serving = window.open(key)
        before = os.fstat(fd)
        if before.st_size != entry.get('object_bytes', size):
            raise LeaseRefused('staged source size changed', kind='integrity')

        def blocks():
            offset = 0
            while offset < size:
                if resource_check is not None:
                    resource_check(f'before_capture_hash:{path.name}')
                raw = os.pread(fd, min(size - offset, SOURCE_HASH_BLOCK_BYTES),
                               entry.get('object_offset', 0) + offset)
                if not raw:
                    raise LeaseRefused('staged source ended before its declared size', kind='integrity')
                offset += len(raw)
                yield raw

        digest = chunks_sha256hex(blocks())
        window.check_fd(fd)
        if file_stat_signature(os.fstat(fd)) != file_stat_signature(before):
            raise LeaseRefused('staged source changed while hashing', kind='integrity')
        if digest != entry['sha256']:
            raise LeaseRefused('staged extent content digest mismatch', kind='integrity')
    resolver.record_serving_tier(path, 'stage', pin_id=str(serving.get('pin_id') or ''),
                                 range_ref=str(serving.get('range_ref') or ''))
    resolver.record_stage_read(path, size)
    return digest


def read_staged_whole_file(path: Path, expected_sha256: str, *,
                           label: str) -> bytes:
    """One whole declared file, staged-pinned under the active tier policy.

    The whole-file counterpart to the checkpoint shared-state staged read:
    the bound map entry (whole file at offset 0, digest-bound to the
    caller's independently pinned ``expected_sha256``) is opened through a
    lifetime-pinned SSD window and read once into an owned buffer with
    sealed size/change fences. The descriptor closes
    and the exact ref releases before the caller decodes: no raw fd or
    mapping escapes, and the returned bytes outlive the lease.
    """
    from .residency_map import residency_resolver
    from .staged_tier_policy import refuse_pool_bulk_read

    where = str(path)
    resolver = residency_resolver()
    if resolver is None:
        raise refuse_pool_bulk_read(where, "readset-not-staged")
    staged = resolver.staged_read(path, expected_sha256=expected_sha256)
    if staged is None:
        raise refuse_pool_bulk_read(where, "readset-not-staged")
    return read_staged_entry(resolver, path, staged, label=label)


def read_staged_entry(resolver, path: Path, staged: dict, *, label: str, sealed=False,
                      delivery_receipt=None, max_bytes: int | None = None, lease=None):
    """The whole of one resolved map entry, read under a lifetime-pinned window.

    ``staged`` is the resolver's answer for ``path``: a whole-file entry
    (``staged_read``) or a range entry (``staged_range``). The entry's bytes
    are read once into an owned buffer under the same size and change
    fences as :func:`read_staged_whole_file`, never from the pool. The
    caller verifies the bytes against the digest it requires.
    """
    raw = _read_staged_material(resolver, path, staged, label=label, sealed=sealed,
                                delivery_receipt=delivery_receipt, max_bytes=max_bytes, lease=lease)
    return raw if sealed else bytes(raw)


def read_staged_buffer(resolver, path: Path, staged: dict, *, label: str,
                       expected_bytes: int) -> bytearray:
    """Read owned mutable bytes bound to the caller's independent exact size.

    The descriptor closes and the exact lease releases before this buffer is
    delivered. The caller retains its independently bound digest/decoder contract.
    """
    return _read_staged_material(resolver, path, staged, label=label,
                                 expected_bytes=expected_bytes)


def _read_staged_material(resolver, path: Path, staged: dict, *, label: str,
                          sealed=False, delivery_receipt=None,
                          max_bytes: int | None = None, expected_bytes: int | None = None, lease=None):
    """Own one pinned entry's read, fences, material and successful accounting."""
    from .staged_lease import LeaseRefused, acquire_entry_window
    from .staged_tier_policy import refuse_pool_bulk_read

    where = str(path)
    size = staged.get("bytes")
    if type(size) is not int or isinstance(size, bool) or size <= 0:
        raise refuse_pool_bulk_read(where, "readset-not-staged")
    if max_bytes is not None:
        if size > max_bytes:
            raise BoundReadLimitExceeded(f"{label}: staged input exceeds its read bound")
    if lease is None:
        window, key = acquire_entry_window(resolver, path, staged)
    else:
        window, key, pinned_entry = lease
        if pinned_entry != staged:
            raise LeaseRefused('group entry differs from immutable binding', kind='integrity')
    witness = None
    raw = None
    try:
        with ExitStack() as scope:
            if lease is None:
                scope.enter_context(window)
            try:
                fd, serving = window.open(key)
                if lease is not None:
                    scope.callback(window.close_fd, fd)
            except LeaseRefused as refusal:
                resolver.record_fallback(path, str(refusal))
                raise
            resolver.record_serving_tier(
                path, "stage", pin_id=str(serving.get("pin_id") or ""),
                range_ref=str(serving.get("range_ref") or ""))
            if expected_bytes is not None and expected_bytes != size:
                raise LeaseRefused(f"{label}-size-divergent", kind="integrity")
            # Sealed bounds before allocation: the held descriptor's size must
            # match the staged entry's, or no buffer is built.
            first = os.fstat(fd)
            if first.st_size != staged.get('object_bytes', size):
                raise LeaseRefused(f"{label}-changed-under-pin",
                                   kind="integrity")
            if delivery_receipt is not None:
                from .file_identity import file_stat_signature

                witness = window.read_receipt(fd, key, serving)
                if witness['source_fd_stat'] != list(file_stat_signature(first)):
                    raise LeaseRefused(f'{label}-changed-under-pin', kind='integrity')
            # One owned buffer, filled in place: the caller's digest hashes
            # these same bytes and the tensor below decodes from them, so one
            # staged read serves verification and decode alike.
            from .io_buffers import SealedBuffer
            raw = SealedBuffer(size) if sealed else bytearray(size)
            view = None if sealed else memoryview(raw)
            try:
                remaining = size
                offset = 0
                object_offset = staged.get('object_offset', 0)
                if sealed:
                    remaining = 0 if raw.fill(fd, source_offset=object_offset, require_eof=False) else size
                else:
                    while remaining > 0:
                        try:
                            moved = os.preadv(fd, [view[offset:offset + remaining]], object_offset + offset)
                        except OSError as exc:
                            raise LeaseRefused(
                                f"{label}-unreadable: {exc.strerror}",
                                kind="availability") from None
                        if moved <= 0:
                            break
                        offset += moved
                        remaining -= moved
                if remaining:
                    raise LeaseRefused(f"{label}-truncated", kind="integrity")
                window.check_fd(fd)
                last = os.fstat(fd)
                if (last.st_ino, last.st_size, last.st_mtime_ns) != (
                        first.st_ino, first.st_size, first.st_mtime_ns):
                    raise LeaseRefused(f"{label}-changed-under-pin", kind="integrity")
                if sealed:
                    digest = raw.seal()
                    raw.require_sealed()
                    if digest != staged.get("sha256"):
                        raise LeaseRefused(f"{label}-digest-mismatch", kind="integrity")
                else:
                    from .digests import bytes_sha256hex
                    if bytes_sha256hex(raw) != staged['sha256']:
                        raise LeaseRefused(f'{label}-digest-mismatch', kind='integrity')
            except BaseException:
                if sealed:
                    raw.close()
                raise
            finally:
                if view is not None:
                    view.release()
        if delivery_receipt is not None:
            # Reaching this gap proves both the native descriptor close and
            # exact-ref release succeeded. No receipt escapes a failed exit.
            witness.update(descriptors_closed=True, lease_released=lease is None)
            delivery_receipt.update(witness)
        resolver.record_stage_read(path, len(raw))
        return raw
    except BaseException:
        if sealed and raw is not None:
            raw.close()
        raise


def read_staged_sealed_file(path: Path, expected_sha256: str, expected_bytes: int, *, label: str,
                            delivery_receipt=None):
    """Return owned immutable whole-file material, pinned through acquisition.

    Always requires the independently bound immutable entry, even with no global tier
    policy. The caller reserves and retains the memfd until its last consumer.
    No pool fallback, partial range, or lease assertion qualifies these bytes.
    """
    from .residency_map import residency_resolver
    from .staged_lease import LeaseRefused
    from .staged_tier_policy import refuse_pool_bulk_read

    resolver = residency_resolver()
    staged = None if resolver is None else resolver.staged_read(
        path, expected_sha256=expected_sha256)
    if staged is None:
        raise refuse_pool_bulk_read(str(path), "original-material-not-staged")
    if (type(expected_bytes) is not int or expected_bytes <= 0 or
            staged.get("bytes") != expected_bytes or staged.get("offset", 0) != 0 or
            staged.get("sha256") != expected_sha256):
        raise LeaseRefused(f"{label}-whole-file-binding-mismatch", kind="integrity")
    raw = read_staged_entry(resolver, path, staged, label=label, sealed=True,
                            delivery_receipt=delivery_receipt)
    return raw
