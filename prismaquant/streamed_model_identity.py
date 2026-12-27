"""Checkpoint and streamed-model identity, verification, and reuse."""
from __future__ import annotations

from contextvars import ContextVar, copy_context
from hmac import compare_digest
import json
import os
from pathlib import Path
import socket
import stat
import tempfile
import threading
import time

from .contract_checks import checkpoint_index_json, strict_json_loads
from .file_identity import file_stat_signature

from prismaquant.dev_mode import dev_mode_enabled, dev_stamp, dev_warning, seal_check
from .digests import (
    DIRECT_ASCII_LAX, DIRECT_ASCII_INDENT2_LAX, DIRECT_ASCII_SPACED_LAX, DIRECT_UTF8_INDENT2_STRICT,
    SafetensorsSpanDigests, file_digest_sha256hex, file_sha256hex, is_sha256hex,
)
from .streamed_identity_cache import (
    STREAMED_MODEL_IDENTITY_CACHE_SCHEMA, STREAMED_MODEL_IDENTITY_SCHEMA,
    TENSOR_INDEX_ORIGIN, _MOUNTINFO, _local_checkpoint_shards, indexed_checkpoint_tensors, _mount_filesystem_type, _read_streamed_model_identity_cache,
    _well_formed_fingerprint, device_number_is_client_local, stat_fingerprint,
    stat_fingerprint_reuse, stat_fingerprint_reusable, validate_streamed_model_identity,
)


_STREAMED_MODEL_CONFIG_PROVENANCE_FIELDS = frozenset({
    "_name_or_path",
    "transformers_version",
})

_SOURCE_IDENTITY_BLOCK_BYTES = 16 * 1024 * 1024
_source_span_indexes = ContextVar("source_span_indexes", default=None)


def _hash_streamed_identity_file(path: Path) -> str:
    indexes = _source_span_indexes.get()
    index = None if indexes is None else indexes.get(path)
    return file_sha256hex(path, block_size=_SOURCE_IDENTITY_BLOCK_BYTES,
                          consume=None if index is None else index.update)


_file_sha256 = _hash_streamed_identity_file


def _source_checkpoint_metadata_sha256(path: Path) -> str:
    """Hash auxiliary bytes without bypassing an active metadata readset."""
    from .staged_whole_file import read_source_metadata_sha256

    return read_source_metadata_sha256(
        path, label="source checkpoint metadata",
        block_size=_SOURCE_IDENTITY_BLOCK_BYTES,
    )


def _streamed_identity_stat_fingerprint(path: Path) -> dict[str, object]:
    """Return the mutation-sensitive local cache key for one source shard."""
    return stat_fingerprint(path.resolve(), path.stat())


SOURCE_CHECKPOINT_IDENTITY_SCHEMA = (
    "prismaquant.source_checkpoint.identity.v1"
)
# The non-shard files the standalone export reads from the checkpoint root:
# `config.json` through `stage_text_only`/`AutoConfig` (streaming_model.py:102
# and the exporter's skeleton build) and the index through
# `_local_checkpoint_shards` and export_native_compressed.py:6092.  A file that
# is absent contributes no row, so one appearing later is a different source.
SOURCE_CHECKPOINT_METADATA_FILES = (
    "config.json",
    "model.safetensors.index.json",
)
# ... plus every `*.py` at the checkpoint root, because a `trust_remote_code`
# checkpoint executes modules from there to build the skeleton (MiniMax-M2
# ships `configuration_minimax_m2.py` and `modeling_minimax_m2.py`;
# DeepSeek-V4 uses the same pattern), discovered per call rather than named
# here.  Every one of
# them is bound, whether or not `auto_map` names it: binding a module nobody
# imports can cost a false refusal, naming only some can cost a false
# admission.
SOURCE_CHECKPOINT_DIGEST_CACHE_SCHEMA = (
    "prismaquant.source_checkpoint.digest_cache.v1"
)


SOURCE_DIGEST_CACHE_SCHEMA = "prismaquant.source-digest-cache.v1"
SOURCE_DIGEST_RECEIPT_SCHEMA = "prismaquant.source-digest-receipt.v1"
DEFAULT_QUIESCENT_SECONDS = 300


def _source_digest_boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


class SourceDigestCache:
    """Store one atomic record per shard. Reuse a digest only while its stat identity holds."""

    def __init__(self, directory, *, source=None,
                 quiescent_seconds: float = DEFAULT_QUIESCENT_SECONDS, read_only=False):
        directory = Path(directory)
        if not directory.is_dir():
            raise ValueError(f"source digest cache is not a directory: {directory}")
        resolved = directory.resolve()
        mode = resolved.stat().st_mode
        if mode & stat.S_IWOTH:
            raise ValueError(f"source digest cache is world-writable, and its entries are "
                             f"trusted as source reads: {resolved}")
        self.read_only = read_only
        if not read_only and not os.access(resolved, os.W_OK | os.X_OK):
            raise ValueError(f"source digest cache is not writable by this process: {resolved}")
        if source is not None:
            root = Path(source).resolve()
            if resolved == root or root in resolved.parents:
                raise ValueError(f"source digest cache lies inside the source it seals: {resolved}")
        self.directory = resolved
        self.quiescent_ns = int(quiescent_seconds * 1e9)
        self._rows: list = []
        self._lock = threading.Lock()

    @staticmethod
    def fingerprint(path: Path) -> dict:
        with Path(path).open("rb") as handle:
            st = os.fstat(handle.fileno())
        fp = stat_fingerprint(path, st)
        return {"leaf": Path(path).name, "ino": fp["inode"], "size": fp["size"],
                "mtime_ns": fp["mtime_ns"], "ctime_ns": fp["ctime_ns"], "_dev": fp["device"]}

    @staticmethod
    def _key(fingerprint: dict) -> dict:
        return {k: v for k, v in fingerprint.items() if not k.startswith("_")}

    key_for_fingerprint = _key

    def _entry_path(self, key: dict) -> Path:
        name = DIRECT_ASCII_SPACED_LAX.sha256(key)
        return self.directory / f"{name}.json"

    def _read(self, entry: Path, key: dict) -> dict | None:
        try:
            raw = entry.read_bytes()
        except FileNotFoundError:
            return None
        try:
            record = strict_json_loads(raw, duplicate=lambda key: ValueError(key))
            ok = (isinstance(record, dict) and record.get("schema") == SOURCE_DIGEST_CACHE_SCHEMA
                  and record.get("algorithm") == "sha256" and record.get("key") == key
                  and is_sha256hex(record.get("digest")))
            if ok:
                writer = record.get("writer")
                stamp = writer.get("adopted", writer) if isinstance(writer, dict) else None
                ok = isinstance(stamp, dict) and type(stamp.get("st_dev")) is int
        except ValueError:
            ok = False
        if not ok:
            raise ValueError(f"source digest cache entry is corrupt or not a {SOURCE_DIGEST_CACHE_SCHEMA} entry "
                             f"for {key['leaf']}: {entry}; remove it to rehash")
        return record

    def require_cached_sha256(self, path: Path) -> str:
        return self._lookup(Path(path), read_only=True)

    def sha256(self, path: Path) -> str:
        return self._lookup(Path(path), read_only=self.read_only)

    def _lookup(self, path, *, read_only):
        before = self.fingerprint(path)
        key = self._key(before)
        entry = self._entry_path(key)
        record = self._read(entry, key)
        if record is not None:
            writer = record["writer"]
            device = writer.get("adopted", writer)["st_dev"]
            live = dict(path=str(path), device=before["_dev"], inode=before["ino"],
                        size=before["size"], mtime_ns=before["mtime_ns"], ctime_ns=before["ctime_ns"])
            if stat_fingerprint_reuse(live, dict(live, device=device)) not in ("exact", "mount"):
                raise ValueError(f"source shard device changed: {path}")
            self._row({"shard": path.name, "how": "cached", "writer": writer})
            return record["digest"]
        if read_only:
            raise ValueError(f"missing cached source digest for {path}")
        started = time.time_ns()
        digest = file_sha256hex(path)
        finished = time.time_ns()
        if self.fingerprint(path) != before:
            raise ValueError(f"source shard changed while hashing: {path}")
        recorded = max(before["mtime_ns"], before["ctime_ns"]) + self.quiescent_ns <= started
        if recorded:
            self._record(entry, key, digest, {
                "host": socket.gethostname(), "boot_id": _source_digest_boot_id(), "pid": os.getpid(),
                "resolved_path": str(path.resolve()), "st_dev": before["_dev"],
                "hash_started_at_ns": started, "hash_finished_at_ns": finished,
                "quiescent_seconds": self.quiescent_ns / 1e9})
        self._row({"shard": path.name, "how": "hashed", "recorded": recorded})
        return digest

    def adopt(self, path: Path, digest: str, *, fingerprint: dict, writer: dict) -> dict:
        """Adopt a verified full read under the same stat and quiescence rules."""
        if self.read_only:
            raise ValueError("cannot adopt into a read-only source digest cache")
        path = Path(path)
        if not is_sha256hex(digest):
            raise ValueError(f"an adopted digest must be 64 lowercase hex digits, got {digest!r}")
        if (not isinstance(writer, dict) or not isinstance(writer.get("kind"), str)
                or not writer["kind"] or "adopted" in writer):
            raise ValueError("an adopted digest needs a writer object naming its non-empty "
                             "'kind' and leaving 'adopted' to this cache")
        try:
            DIRECT_ASCII_SPACED_LAX.encoded(writer)
        except (TypeError, ValueError) as error:
            raise ValueError(f"an adopted digest's writer is not JSON: {error}") from None
        now = self.fingerprint(path)
        if now != fingerprint:
            raise ValueError(f"source shard changed since the adopting owner fenced it: {path}")
        adopted_at = time.time_ns()
        if max(now["mtime_ns"], now["ctime_ns"]) + self.quiescent_ns > adopted_at:
            raise ValueError(
                f"source shard is not quiescent (changed within {self.quiescent_ns / 1e9:g} s), "
                f"so its digest is not adopted: {path}")
        key = self._key(now)
        entry = self._entry_path(key)
        self._record(entry, key, digest, {**writer, "adopted": {
            "host": socket.gethostname(), "boot_id": _source_digest_boot_id(), "pid": os.getpid(),
            "resolved_path": str(path.resolve()), "st_dev": now["_dev"],
            "adopted_at_ns": adopted_at, "quiescent_seconds": self.quiescent_ns / 1e9}})
        return self._read(entry, key)

    def _record(self, entry: Path, key: dict, digest: str, writer: dict) -> None:
        body = DIRECT_ASCII_INDENT2_LAX.text({
            "schema": SOURCE_DIGEST_CACHE_SCHEMA, "algorithm": "sha256", "key": key,
            "digest": digest, "writer": writer,
        })
        fd, temporary = tempfile.mkstemp(prefix=".entry-", dir=self.directory)
        try:
            with os.fdopen(fd, "w") as handle:
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o644)
            try:
                os.link(temporary, entry)
            except FileExistsError:
                existing = self._read(entry, key)
                if existing is not None and not compare_digest(existing["digest"], digest):
                    raise ValueError(
                        f"two full reads of {key['leaf']} with one stat identity disagree: "
                        f"{existing['digest']} recorded, {digest} read now ({entry})") from None
        finally:
            os.unlink(temporary)

    def _row(self, row: dict) -> None:
        with self._lock:
            self._rows.append(row)

    def receipt(self) -> dict:
        """How each shard digest this cache served was established, for a receipt."""
        with self._lock:
            rows = sorted(self._rows, key=lambda row: (row["shard"], row["how"]))
        cached = sum(row["how"] == "cached" for row in rows)
        return {"schema": SOURCE_DIGEST_RECEIPT_SCHEMA, "cache": str(self.directory),
                "mode": "stat-bound" if cached else "hashed",
                "cached_shards": cached, "hashed_shards": len(rows) - cached, "shards": rows}


def adopt_built_source_identity(owner, identity_cache_path):
    """Let the capture owner check and reuse the proof this pass wrote."""
    if identity_cache_path is None or not Path(identity_cache_path).is_file():
        return 0
    if owner.adopted_identity_cache_sha256 is not None:
        return 0
    return owner.adopt_streamed_identity_cache(identity_cache_path)


def _read_source_checkpoint_digest_cache(
    cache_path: Path,
) -> dict[str, dict[str, object]]:
    """Digests keyed by the six-field stat fingerprint of the file they cover.

    A corrupt or foreign cache is not an error: it simply reuses nothing.
    Both modes then hash every shard; dev mode also prints a ``[DEV-MODE]``
    line with the byte count first (PQ #1147). The cache can only ever make the identity CHEAPER,
    never different -- the fingerprint it keys on includes ``ctime_ns``, which
    ``utime`` cannot restore after an in-place same-size rewrite.
    """
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != SOURCE_CHECKPOINT_DIGEST_CACHE_SCHEMA
    ):
        return {}
    entries = payload.get("entries")
    if not isinstance(entries, list):
        return {}
    reusable: dict[str, dict[str, object]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        fingerprint = entry.get("fingerprint")
        digest = str(entry.get("sha256", "")).lower()
        if not isinstance(fingerprint, dict) or not is_sha256hex(digest):
            continue
        reusable[canonical_fingerprint_key(fingerprint)] = {
            "fingerprint": fingerprint,
            "sha256": digest,
        }
    return reusable


canonical_fingerprint_key = DIRECT_ASCII_LAX.text


def portable_fingerprint_key(fingerprint: dict[str, object]) -> str:
    """The digest-cache lookup key ignoring the client device number."""
    return canonical_fingerprint_key(
        {key: value for key, value in fingerprint.items()
         if key != "device"})


def source_identity_hash_threads() -> int:
    """Worker count for hashing uncached source shards.

    ``PRISMAQUANT_SOURCE_HASH_THREADS`` overrides; 1 restores the serial
    loop. The default is the CPU affinity this process was given (PrismaBuild
    assigns it per action), because each worker is one sequential read plus
    one sha256 stream and ``hashlib`` releases the GIL on the 16 MiB updates:
    the pool can use exactly the cores it was admitted to and no more. There is
    no fixed I/O cap -- a slow backing store (a spinning-disk NFS pool, say)
    is the caller's measured fact, so it sets the override rather than every
    caller paying a guessed limit.
    """
    raw = str(os.environ.get("PRISMAQUANT_SOURCE_HASH_THREADS", "")).strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return max(1, len(os.sched_getaffinity(0)))


def _hash_one_source_shard(path: Path, fingerprint: dict[str, object]) -> str:
    digest = _file_sha256(path)
    if _streamed_identity_stat_fingerprint(path) != fingerprint:
        raise RuntimeError(
            f"source checkpoint shard changed while hashing: {path}"
        )
    return digest


def sha256_files(paths) -> list[str]:
    """Whole-file SHA-256 of each path in input order, on the source-shard pool.

    Each file must keep its stat fingerprint while it is read; the first
    failure in input order is the one raised.
    """
    return _hash_source_shards([(Path(p), _streamed_identity_stat_fingerprint(Path(p))) for p in paths])


def _hash_source_shards(
    work, *, workers=None, hash_one=None,
) -> list[str]:
    """Hash each ``(path, fingerprint)`` pair, returning digests in input order.

    The fingerprint was taken before hashing and is re-checked after, per
    shard, exactly as the serial loop does. When several shards fail, the
    error raised is the first one in input order, whatever order the workers
    finished in, so a refusal names the same shard on every run.
    """
    hash_one = _hash_one_source_shard if hash_one is None else hash_one
    threads = min(source_identity_hash_threads() if workers is None else workers, len(work))
    if threads <= 1:
        return [hash_one(path, fp) for path, fp in work]
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(
        max_workers=threads, thread_name_prefix="source-hash"
    )
    try:
        futures = [
            pool.submit(copy_context().run, hash_one, path, fp) for path, fp in work
        ]
        # `.result()` in submission order: the first failure in `ordered`
        # order is the one raised.
        return [future.result() for future in futures]
    finally:
        # On a refusal, do not start reading shards nobody will use; workers
        # already inside a read finish it (a thread cannot be interrupted).
        pool.shutdown(wait=True, cancel_futures=True)


def _digest_cache_entries(
    reusable: dict[str, dict[str, object]],
    fingerprints: list[dict[str, object]],
    *,
    current_bytes: bool = False,
) -> list[dict[str, object] | None]:
    """Stored source metadata, including the original fence as well as its digest.

    A dev provenance mismatch reuses the record, never republishes its digest
    under the running object's fingerprint. Both publishing callers retain the
    returned original fence; byte-proof consumers use strict stat reuse.
    """
    dev = dev_mode_enabled() and not current_bytes
    key_for = (lambda fp: fp['path']) if dev else portable_fingerprint_key
    index: dict[str, dict[str, object]] = {}
    tainted: set[str] = set()
    for entry in reusable.values():
        stored = entry.get('fingerprint') if isinstance(entry, dict) else None
        if not _well_formed_fingerprint(stored):
            continue
        key = key_for(stored)
        if key in tainted:
            continue
        prior = index.get(key)
        if prior is None:
            index[key] = entry
        elif prior.get('sha256') != entry.get('sha256'):
            tainted.add(key)
            index.pop(key, None)
    found = []
    drifted = []
    for live in fingerprints:
        entry = reusable.get(canonical_fingerprint_key(live))
        if entry is None and _well_formed_fingerprint(live):
            candidate = index.get(key_for(live))
            if candidate is not None:
                stored = candidate['fingerprint']
                if stat_fingerprint_reusable(live, stored):
                    entry = candidate
                elif dev:
                    entry = candidate
                    drifted.append({'recorded': stored, 'running': live})
        found.append(entry)
    if drifted:
        seal_check('source cache stat metadata', [row['recorded'] for row in drifted],
            [row['running'] for row in drifted], where='source digest cache')
    return found



def build_source_checkpoint_identity(
    source_model: str | Path,
    *,
    extra_shard_paths: object = (),
    digest_cache_path: str | Path | None = None,
    streamed_identity_cache_path: str | Path | None = None,
    source_authentication=None,
    current_bytes: bool = False,
) -> dict[str, object]:
    """Content identity of the exact safetensors byte set a run consumes.

    This is the runner-free half of :func:`build_streamed_model_identity`, for
    consumers that hold a checkpoint path rather than a live streaming runner
    -- the standalone compressed-tensors export resume cache is the first
    (PrismaQuant #340). It binds file CONTENT, so a same-size, same-header
    value edit is a different source, and the same bytes under a different
    directory are the same source.

    The weight bytes are not the whole source.
    :data:`SOURCE_CHECKPOINT_METADATA_FILES` names the non-shard files the
    export reads from the checkpoint root, and their sha256 is folded into
    the same ``content_sha256``: ``config.json`` decides the skeleton the
    payloads were quantized against -- the dtype map, ``tie_word_embeddings``,
    any ``quantization_config``, the layer counts -- and
    ``model.safetensors.index.json`` decides which shard each tensor is read
    from.  Every ``*.py`` at the checkpoint root joins them, because a
    ``trust_remote_code`` checkpoint executes modules from there to build the
    skeleton; all of them are bound rather than only those ``auto_map`` names,
    which can refuse falsely but never admit falsely.
    Editing any of them changes what a replayed ``layer_NNN.pt`` means while
    every shard byte stays identical.  They are kilobytes, so they are hashed
    on every call rather than cached.

    ``digest_cache_path`` makes the read happen once per (file, machine): a
    shard whose complete stat fingerprint still matches reuses its recorded
    digest instead of rereading that shard. Discovery, metadata hashing,
    digest-cache JSON handling and identity construction still run. Without
    this cache, every call hashes every shard.

    ``current_bytes`` requires mutation-sensitive stat reuse even in dev mode.
    It is for identities that authorize reading current cached weights, rather
    than retaining recorded source provenance after metadata drift.

    ``streamed_identity_cache_path`` reuses a complete current streamed proof
    instead of rereading shards. Missing or drifted coverage refuses; this
    explicit handoff never falls back to bulk hashing. Raw metadata is still
    read and hashed by this owner.

    An explicit qualified original ``source_authentication`` owner supplies
    independently bound expected whole-file descriptors instead. Config/index
    interpretation is authenticated by that owner; each actual tensor delivery
    still verifies its held bytes and reports them separately. This keeps the
    same identity schema/content meaning and accepts no legacy stat cache or
    extra shard roster. It does not qualify original device/capture admission.
    """
    from prismaquant.cost_stage_checkpoint import canonical_json_sha256

    if streamed_identity_cache_path is not None and digest_cache_path is not None:
        raise ValueError('source identity accepts only one digest cache input')
    if source_authentication is not None:
        if digest_cache_path is not None or streamed_identity_cache_path is not None or extra_shard_paths:
            raise RuntimeError('original checkpoint identity accepts no stat cache or extra roster')
        from .calibration_capture_cache import original_checkpoint_description

        descriptor = original_checkpoint_description(source_model, source_authentication)
        shards = [{key: row[key] for key in ('name', 'size', 'sha256')}
                  for row in descriptor['shards']]
        metadata = [row for row in descriptor['metadata']
                    if row['name'] in SOURCE_CHECKPOINT_METADATA_FILES or row['name'].endswith('.py')]
        value = {'schema': SOURCE_CHECKPOINT_IDENTITY_SCHEMA,
                 'shards': shards, 'metadata': sorted(metadata, key=lambda row: row['name'])}
        return {**value, 'content_sha256': canonical_json_sha256(
            value, where='source checkpoint content identity')}
    root = Path(source_model)
    checkpoint_weight_map, indexed_shards = _local_checkpoint_shards(source_model)
    shard_paths = {Path(path).resolve() for path in (indexed_shards or ())}
    for path in extra_shard_paths or ():
        shard_paths.add(Path(path).resolve())
    missing = sorted(str(path) for path in shard_paths if not path.is_file())
    if missing:
        raise RuntimeError(
            f"source checkpoint identity references missing shards: "
            f"{missing[:8]}"
        )
    if not shard_paths:
        raise RuntimeError(
            f"source checkpoint identity found no safetensors shards under "
            f"{root}; refusing to stamp an unidentified source"
        )
    ordered = sorted(shard_paths, key=str)
    # Name each shard by its position INSIDE the checkpoint. A Hugging Face
    # snapshot dir holds symlinks into `blobs/`, so the resolved path is named
    # by an LFS hash; naming shards by that would make the SAME checkpoint
    # reached through a snapshot and through a plain directory two different
    # sources. Recover the in-checkpoint spelling from the directory listing.
    name_by_resolved = {str((root / name).resolve()): name
                        for name in sorted(set((checkpoint_weight_map or {}).values()))}
    if root.is_dir():
        for entry in root.rglob("*.safetensors"):
            try:
                name_by_resolved.setdefault(
                    str(entry.resolve()), str(entry.relative_to(root))
                )
            except (OSError, ValueError):
                continue

    if streamed_identity_cache_path is not None and extra_shard_paths:
        raise ValueError('streamed source proof accepts no extra shard roster')
    reusable = (
        _read_source_checkpoint_digest_cache(Path(digest_cache_path))
        if digest_cache_path is not None
        and Path(digest_cache_path).is_file()
        else {}
    )

    fingerprints = [_streamed_identity_stat_fingerprint(path) for path in ordered]
    if streamed_identity_cache_path is not None:
        reusable = _strict_streamed_digest_entries(
            Path(streamed_identity_cache_path), root=root,
            checkpoint_weight_map=checkpoint_weight_map,
            fingerprints=fingerprints,
        )
    cached_entries = _digest_cache_entries(
        reusable, fingerprints,
        current_bytes=current_bytes or streamed_identity_cache_path is not None,
    )
    digests = [str(entry['sha256']) if entry is not None else None for entry in cached_entries]
    recorded_fingerprints = [entry['fingerprint'] if entry is not None and
        not stat_fingerprint_reusable(live, entry['fingerprint']) else live
        for live, entry in zip(fingerprints, cached_entries, strict=True)]
    misses = [index for index, digest in enumerate(digests) if digest is None]
    if misses and streamed_identity_cache_path is not None:
        raise RuntimeError('streamed source proof is incomplete; regenerate the source proof before binding')
    if misses and dev_mode_enabled():
        # The digests key every cache, so a miss is hashed in both modes
        # (PQ #1147): dev mode only says so, loudly. Campaign rows declare a
        # covering cache and never reach this.
        total = sum(int(fingerprints[index]["size"]) for index in misses)
        where = (f"the declared digest cache {digest_cache_path} does not "
                 "cover them" if digest_cache_path is not None
                 else "no digest cache is declared")
        dev_warning(
            f"source rehash of {total} bytes across {len(misses)} shard(s): "
            f"{where}; hashing them now")
    for index, digest in zip(
        misses,
        _hash_source_shards(
            [(ordered[index], fingerprints[index]) for index in misses]
        ),
    ):
        digests[index] = digest

    entries: list[dict[str, object]] = []
    shards: list[dict[str, object]] = []
    for path, fingerprint, digest in zip(ordered, recorded_fingerprints, digests):
        assert digest is not None
        entries.append({"fingerprint": fingerprint, "sha256": digest})
        # Relocating a checkpoint does not change its bytes, so the identity
        # is never keyed on the absolute path.
        name = name_by_resolved.get(str(path))
        if name is None:
            try:
                name = str(path.relative_to(root.resolve()))
            except ValueError:
                name = path.name
        shards.append({
            "name": name,
            "size": int(fingerprint["size"]),
            "sha256": digest,
        })
    shards.sort(key=lambda row: (str(row["name"]), str(row["sha256"])))

    # The non-shard files the export reads.  Kilobytes each, so no digest
    # cache: hashing them costs less than deciding not to.
    metadata_names = list(SOURCE_CHECKPOINT_METADATA_FILES)
    if root.is_dir():
        # `trust_remote_code` checkpoints build their skeleton from modules at
        # the checkpoint root, so those are read bytes too.  All of them, not
        # only the ones `auto_map` names: over-binding refuses falsely, and
        # under-binding admits falsely.
        metadata_names += sorted(
            path.name for path in root.glob("*.py") if path.is_file()
        )
    metadata: list[dict[str, object]] = []
    for name in metadata_names:
        path = root / name
        if not path.is_file():
            continue
        fingerprint = _streamed_identity_stat_fingerprint(path)
        digest = _source_checkpoint_metadata_sha256(path)
        if _streamed_identity_stat_fingerprint(path) != fingerprint:
            raise RuntimeError(
                f"source checkpoint metadata changed while hashing: {path}"
            )
        metadata.append({
            "name": name,
            "size": int(fingerprint["size"]),
            "sha256": digest,
        })
    metadata.sort(key=lambda row: str(row["name"]))

    identity = {
        "schema": SOURCE_CHECKPOINT_IDENTITY_SCHEMA,
        "shards": shards,
        "metadata": metadata,
        "content_sha256": canonical_json_sha256(
            {
                "schema": SOURCE_CHECKPOINT_IDENTITY_SCHEMA,
                "shards": shards,
                "metadata": metadata,
            },
            where="source checkpoint content identity",
        ),
    }

    if digest_cache_path is not None:
        from prismaquant.cost_stage_checkpoint import atomic_write_bytes

        try:
            atomic_write_bytes(
                Path(digest_cache_path),
                DIRECT_UTF8_INDENT2_STRICT.encoded(
                    {
                        "schema": SOURCE_CHECKPOINT_DIGEST_CACHE_SCHEMA,
                        "entries": entries,
                    }
                ),
            )
        except OSError:
            # The digest cache is an optimization. A read-only or full cache
            # directory costs a re-read next time; it never changes identity.
            pass
    return identity


SOURCE_MODEL_BINDING_SCHEMA = "prismaquant.source_model_binding.v1"
NATIVE_SOURCE_MODEL_BINDING_SCHEMA = "prismaquant.source_model_binding.v2"
NATIVE_FP8_SOURCE_DECODE = "prismaquant.native_fp8_source_decode.v2"
_SOURCE_MODEL_DTYPES = frozenset({
    "torch.bfloat16", "torch.float16", "torch.float32",
})


def resolve_source_checkpoint_path(
    source_model: str | Path, *, local_files_only: bool = False,
) -> Path:
    """Resolve one original local checkpoint, using the Hub's snapshot owner."""
    root = Path(source_model)
    if root.is_dir():
        return root
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=str(source_model), local_files_only=local_files_only,
    ))


def source_model_decode_contract(original_checkpoint_root: str | Path) -> str | None:
    """Bind text weights to the same scaled decoder that installs them.

    Plain checkpoints keep their v1 binding even with a stale quantization config.
    """
    from .source_read_plan import _PACKED_BYTE_DTYPES, live_weight_map, scaled_source_descriptor

    root = Path(original_checkpoint_root)
    raw, _ = _local_checkpoint_shards(root, loads=checkpoint_index_json)
    if raw is None:
        return None
    headers = checkpoint_shard_headers(root, raw)

    def row(shard, name):
        value = headers[Path(shard).name].get(name)
        if not isinstance(value, dict):
            raise ValueError(f"source header {shard} is missing tensor {name!r}")
        return value

    def scaled_weight(key):
        dtype = row(raw[key], key).get("dtype", "")
        return dtype.startswith("F8_") or (dtype in _PACKED_BYTE_DTYPES and key.rpartition(".")[2] == "weight")

    if not any(map(scaled_weight, raw)):
        return None

    from .layer_streaming import _build_fp8_scale_inv_map, construction_multimodal
    from .ngram_source import table_patterns, table_tensors
    from .model_profiles import detect_profile
    from .staged_whole_file import read_source_metadata_text

    config = json.loads(read_source_metadata_text(
        root / "config.json", label="native FP8 source config"))
    profile = detect_profile(str(root), config=config)
    profile._declare_checkpoint_index({"weight_map": raw})
    multimodal = construction_multimodal(profile, False)
    _, live_names = live_weight_map(
        raw, str(root),
        lambda name: profile.checkpoint_to_live_name(name, multimodal=multimodal),
    )
    patterns = table_patterns(None, config, profile)
    tables = table_tensors(raw, patterns, required=False) if patterns is not None else ()
    native = {name: key for name, key in live_names.items()
              if key not in tables and scaled_weight(key)
              and profile.checkpoint_to_live_name(key, multimodal=False) is not None}
    if not native:
        return None
    scales = _build_fp8_scale_inv_map(
        str(root), multimodal=multimodal, raw_weight_map=raw,
        profile=profile, config=config, active_weights=native,
    )
    planes = {key for _, key in scales.values()}
    for name, key in native.items():
        if key in planes:
            continue
        if name not in scales:
            raise ValueError(f"native FP8 or packed source weight {name!r} has no supported block-scale pair")
        shard, scale = scales[name]
        scaled_source_descriptor(key, row(raw[key], key), scale, row(shard, scale), config,
                                 mxfp4=name in scales.mxfp4_names)
    return NATIVE_FP8_SOURCE_DECODE


def render_file_digest(path: Path, observed: dict) -> str:
    """Hash an open cache file and record the identity used for the read."""
    if path not in observed:
        entry = file_stat_signature(path.lstat())
        with path.open("rb") as stream:
            signature = file_stat_signature(os.fstat(stream.fileno()))
            digest = file_digest_sha256hex(stream)
        observed[path] = ((entry, signature), digest)
        require_render_files_unchanged({path: observed[path]})
    return observed[path][1]


def require_render_files_unchanged(observed: dict) -> None:
    for path, (signature, _) in observed.items():
        if (file_stat_signature(path.lstat()), file_stat_signature(path.stat())) != signature:
            raise ValueError(f"Cache file changed during render or replay: {path}")


def read_production_cache_index(path, digest_file=file_digest_sha256hex, *, expected_sha256=None):
    """Read a trusted cache index and verify the bytes of the open file."""
    import pickle

    path = Path(path)
    with path.open("rb") as stream:
        signature = stat_fingerprint(path, os.fstat(stream.fileno()))
        digest = digest_file(stream)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("Production cache index SHA-256 differs from the KL receipt")
        stream.seek(0)
        cache = pickle.load(stream)
        if signature != stat_fingerprint(path, path.stat()):
            raise ValueError("Production cache index changed while it was open")
    return cache, digest


def indexed_source_geometry(model_path, prefixes):
    from .source_read_plan import source_geometry

    return source_geometry({
        str(shard): [(key, key) for key in keys]
        for shard, keys in indexed_checkpoint_tensors(model_path, prefixes).items()
    }, {})


def checkpoint_shard_headers(root, weight_map, *, unindexed=()):
    """Require exact agreement between each shard header and the index."""
    from .source_read_plan import read_safetensors_header

    by_shard = {}
    for key, name in weight_map.items():
        by_shard.setdefault(name, set()).add(key)
    for name in unindexed:
        by_shard.setdefault(name, None)
    headers = {}
    for name, owned in by_shard.items():
        path = Path(root) / name
        header, _, _ = read_safetensors_header(
            str(path), loads=lambda raw: strict_json_loads(raw, duplicate=lambda key: ValueError(
                f"{path}: duplicate safetensors header key {key!r}")))
        actual = header.keys() - {"__metadata__"}
        if owned is not None and owned != actual:
            raise ValueError(
                f"{path}: checkpoint shard ownership mismatch. "
                f"Missing keys: {sorted(owned - actual)[:8]}. "
                f"Unowned keys: {sorted(actual - owned)[:8]}.")
        headers[name] = header
    return headers


def checkpoint_read_fence(root: str | Path, *, weight_map=None) -> dict:
    """Record the directory entries and files used by checkpoint loaders."""
    root = Path(root)
    def signature(path):
        return stat_fingerprint(path, path.lstat()), stat_fingerprint(path, path.stat())

    paths = {root, *root.glob("*.py")}
    paths.update(root / name for name in SOURCE_CHECKPOINT_METADATA_FILES
                 if (root / name).exists())
    fence = {path: signature(path) for path in paths}
    if weight_map is None:
        weight_map, _ = _local_checkpoint_shards(root, loads=checkpoint_index_json)
        if weight_map:
            checkpoint_shard_headers(root, weight_map)
    if not weight_map:
        raise ValueError(f"Checkpoint has no indexed safetensors under {root}")
    fence.update({root / name: signature(root / name) for name in set(weight_map.values())})
    require_checkpoint_read_fence(fence)
    return fence


def require_checkpoint_read_fence(fence: dict) -> None:
    """Refuse changes to a checkpoint entry or its target during a load."""
    for path, expected in fence.items():
        try:
            actual = (stat_fingerprint(path, path.lstat()), stat_fingerprint(path, path.stat()))
        except OSError as exc:
            raise ValueError(f"Checkpoint source changed during load: {path}") from exc
        if actual != expected:
            raise ValueError(f"Checkpoint source changed during load: {path}")


def authorized_staged_weight_map(staged, original):
    staged_map, _ = _local_checkpoint_shards(staged, loads=checkpoint_index_json)
    if not staged_map or any(original.get(key) != shard for key, shard in staged_map.items()):
        raise ValueError("Staged checkpoint index is not a subset of the verified original index")
    return staged_map


def build_source_model_binding(
    original_checkpoint_root: str | Path,
    *,
    dtype,
    digest_cache_path: str | Path | None = None,
    streamed_identity_cache_path: str | Path | None = None,
    local_files_only: bool = False,
) -> dict[str, object]:
    """Bind checkpoint bytes and effective load dtype for cache reuse.

    The checkpoint is the original source, before text-only staging. Native
    v2 also binds the text-head/body decoder; it does not attest MTP or visual
    delivery. Live model mutation after loading is outside this contract.
    """
    effective_dtype = str(dtype)
    if effective_dtype not in _SOURCE_MODEL_DTYPES:
        raise ValueError(f"source model binding has unsupported dtype {dtype!r}")
    root = resolve_source_checkpoint_path(
        original_checkpoint_root, local_files_only=local_files_only,
    )
    decode = source_model_decode_contract(root)
    binding = {
        "schema": NATIVE_SOURCE_MODEL_BINDING_SCHEMA if decode else SOURCE_MODEL_BINDING_SCHEMA,
        "checkpoint": build_source_checkpoint_identity(
            root, digest_cache_path=digest_cache_path, current_bytes=True,
            streamed_identity_cache_path=streamed_identity_cache_path,
        ),
        "effective_dtype": effective_dtype,
    }
    if decode is not None:
        binding["source_decode"] = decode
    return binding


def validate_source_model_binding(
    value: object, *, where: str = "source model binding",
) -> dict[str, object]:
    """Parse one serialized checkpoint/dtype binding without rereading source."""
    from collections.abc import Mapping
    from .cost_stage_checkpoint import canonical_json, canonical_json_sha256

    fields = {"schema", "checkpoint", "effective_dtype"}
    if isinstance(value, Mapping) and value.get("schema") == NATIVE_SOURCE_MODEL_BINDING_SCHEMA:
        fields.add("source_decode")
        valid_decode = value.get("source_decode") == NATIVE_FP8_SOURCE_DECODE
    else:
        valid_decode = isinstance(value, Mapping) and value.get("schema") == SOURCE_MODEL_BINDING_SCHEMA
    if (not isinstance(value, Mapping)
            or set(value) != fields or not valid_decode
            or not isinstance(value.get("effective_dtype"), str)
            or value.get("effective_dtype") not in _SOURCE_MODEL_DTYPES):
        raise ValueError(f"{where} has an invalid source model binding")
    checkpoint = value["checkpoint"]
    if (not isinstance(checkpoint, Mapping)
            or set(checkpoint) != {"schema", "shards", "metadata", "content_sha256"}
            or checkpoint.get("schema") != SOURCE_CHECKPOINT_IDENTITY_SCHEMA):
        raise ValueError(f"{where} has an invalid checkpoint identity")
    for field in ("shards", "metadata"):
        rows = checkpoint[field]
        if not isinstance(rows, list) or (field == "shards" and not rows):
            raise ValueError(f"{where} checkpoint {field} must be a list")
        names = set()
        for row in rows:
            if (not isinstance(row, Mapping)
                    or set(row) != {"name", "size", "sha256"}
                    or not isinstance(row.get("name"), str)
                    or not row["name"] or row["name"] in names
                    or Path(row["name"]).is_absolute()
                    or ".." in Path(row["name"]).parts
                    or type(row.get("size")) is not int or row["size"] < 0
                    or not is_sha256hex(row.get("sha256"))):
                raise ValueError(f"{where} checkpoint {field} row is malformed")
            names.add(row["name"])
    body = {key: checkpoint[key] for key in ("schema", "shards", "metadata")}
    if checkpoint["content_sha256"] != canonical_json_sha256(
            body, where=f"{where} checkpoint"):
        raise ValueError(f"{where} checkpoint content identity does not match")
    return canonical_json(dict(value), where=where)


def _streamed_cache_shard_records(cached, identity, *, where):
    fingerprints = cached.get('fingerprints')
    if not isinstance(fingerprints, list) or not fingerprints:
        raise RuntimeError(f'{where} has no fingerprints')
    fingerprint_by_path = {}
    for index, row in enumerate(fingerprints):
        if not isinstance(row, dict) or not isinstance(row.get('path'), str):
            raise RuntimeError(f'{where} fingerprint {index} is malformed')
        path = str(Path(row['path']).resolve())
        if path in fingerprint_by_path:
            raise RuntimeError(f'{where} repeats shard path {path}')
        fingerprint_by_path[path] = row
    shard_by_path = {}
    for index, row in enumerate(identity['shards']):
        if not isinstance(row, dict) or not isinstance(row.get('path'), str):
            raise RuntimeError(f'{where} shard {index} has no exact path')
        path = str(Path(row['path']).resolve())
        if path in shard_by_path:
            raise RuntimeError(f'{where} repeats shard path {path}')
        shard_by_path[path] = row
    if set(shard_by_path) != set(fingerprint_by_path):
        raise RuntimeError(f'{where} fingerprint coverage differs from its shard identity')
    return fingerprint_by_path, shard_by_path


def _strict_streamed_digest_entries(cache_path, *, root, checkpoint_weight_map,
                                   fingerprints):
    where = f'streamed source proof {cache_path}'
    try:
        cached, identity = _read_streamed_model_identity_cache(
            cache_path, source_model=str(root))
        if cached.get('source') != str(root):
            raise RuntimeError('source root differs')
        recorded, shards = _streamed_cache_shard_records(cached, identity, where=where)
        live = {str(row['path']): row for row in fingerprints}
        if set(live) != set(shards) or identity.get('checkpoint_weight_map') != checkpoint_weight_map:
            raise RuntimeError('complete checkpoint roster differs')
        entries = {}
        for path, current in live.items():
            old, shard = recorded[path], shards[path]
            if (not _well_formed_fingerprint(old)
                    or old['path'] != path
                    or set(shard) != {'path', 'size', 'sha256'}
                    or shard['path'] != path
                    or type(shard['size']) is not int or shard['size'] <= 0
                    or shard['size'] != old['size']
                    or not is_sha256hex(shard['sha256'])
                    or not stat_fingerprint_reusable(current, old)):
                raise RuntimeError(f'current shard/stat correspondence differs: {path}')
            entries[canonical_fingerprint_key(old)] = {
                'fingerprint': old, 'sha256': shard['sha256'],
            }
        return entries
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f'{where} cannot bind current source bytes: {exc}; regenerate the '
            'complete source proof before binding; refusing a bulk rehash'
        ) from exc


def _streamed_identity_record(*, config_dict, mapping, shards, checkpoint_weight_map,
                              source_model, resolved_commit):
    """The existing v1 identity serialization, shared by admitted source intake."""
    from .cost_stage_checkpoint import canonical_json, canonical_json_sha256

    value_bearing = {
        "config": canonical_json(config_dict, where="streamed model config"),
        "weight_map": mapping,
        "shards": shards,
    }
    if checkpoint_weight_map is not None:
        value_bearing["checkpoint_weight_map"] = checkpoint_weight_map
    return {
        "schema": STREAMED_MODEL_IDENTITY_SCHEMA,
        "source": str(source_model),
        "resolved_commit": resolved_commit,
        "content_sha256": canonical_json_sha256(
            value_bearing, where="streamed model content identity"),
        **value_bearing,
    }




def _original_streamed_identity(runner, source_model, config_dict, mapping, owner):
    """Existing v1 identity from admitted expected descriptors and owned resolution."""
    from .digests import indent2_json_file_bytes
    from .layer_streaming import construction_multimodal
    from .model_profiles import detect_profile
    from .sensitivity_probe import text_only_stage_config
    from .source_read_plan import live_weight_map
    from .streaming_model import _streaming_auto_config_from_bytes, _skeleton_config_and_class

    context = runner.context
    if context.source_snapshot_only or context.source_scope is not None:
        raise RuntimeError('original identity requires a complete body resolution')
    from .calibration_capture_cache import original_checkpoint_description

    descriptor = original_checkpoint_description(source_model, owner)
    original = descriptor['config']
    profile = detect_profile(source_model, config=original)
    profile._declare_checkpoint_index(descriptor['index'])
    construction = construction_multimodal(profile, False)
    derived = original if construction else text_only_stage_config(original, profile=profile)
    derived = original if derived is None else derived
    expected_config = _streaming_auto_config_from_bytes(
        source_model, indent2_json_file_bytes(derived), resource_check=owner.resource_check)
    expected_config, _ = _skeleton_config_and_class(
        expected_config, multimodal=construction, log_prefix='[original-identity]')
    if canonical_streamed_model_semantic_config(config_dict) != canonical_streamed_model_semantic_config(
            expected_config.to_dict()):
        raise RuntimeError('original identity resolved config differs from authenticated bootstrap')
    expected_shards, expected_mapping = live_weight_map(
        descriptor['index']['weight_map'], source_model,
        lambda key: profile.checkpoint_to_live_name(key, multimodal=construction))
    if (mapping != dict(sorted(expected_mapping.items()))
            or dict(context.weight_shard) != expected_shards):
        raise RuntimeError('original identity live/config/index/shard roster differs')
    shards = [{key: row[key] for key in ('path', 'size', 'sha256')}
              for row in descriptor['shards']]
    return _streamed_identity_record(
        config_dict=config_dict, mapping=mapping, shards=shards,
        checkpoint_weight_map=descriptor['index']['weight_map'], source_model=source_model,
        resolved_commit=getattr(runner.model.config, '_commit_hash', None))


def build_streamed_model_identity(
    runner: StreamedCausalLM,
    source_model: str,
    *,
    identity_cache_path: str | Path | None = None,
    identity_cache_bytes: bytes | None = None,
    digest_cache_path: str | Path | None = None,
    refuse_uncovered: str | None = None,
) -> dict[str, object]:
    """Hash the complete checkpoint backing a streamed cost run.

    End-to-end KL/adjoint values depend on every body/head/norm weight, so a
    path, index, or target-unit hash is insufficient.  This hashes each unique
    source shard exactly once and folds those digests together with the live
    checkpoint-key map and resolved config.  It is an initialization integrity
    pass, not a residency mechanism; decoder execution still uses the existing
    streaming cache.

    ``identity_cache_bytes`` is a read-only cache the caller already read
    and bound by digest (the Stage B head slice, PQ #1010): it is parsed and
    reused exactly like a cache file, and nothing is ever written back.

    ``digest_cache_path`` is a runner-free source digest cache
    (:func:`build_source_checkpoint_identity`'s format), made by a CPU-only
    quantum upstream of this pass (PQ #1374). A shard the identity cache
    does not cover reuses its digest when the same fingerprint predicate
    admits it. ``refuse_uncovered`` turns any shard still uncovered after
    both caches into a refusal before a byte is hashed; its text names the
    quantum that should have produced the proof.

    With an explicitly selected qualified original owner on the context,
    owned config/index resolution and the complete live/checkpoint shard roster
    must agree with its independently authenticated publisher descriptors.
    The existing v1 serializer binds those expected whole-file facts without
    pool discovery, stat/cache reuse or redundant bulk hashing. Actual decoder
    deliveries remain independently verified and separately receipted; legacy
    identity/cache inputs refuse and original CUDA admission remains closed.
    """
    from prismaquant.cost_stage_checkpoint import (
        canonical_json,
        canonical_json_sha256,
    )

    if identity_cache_bytes is not None and identity_cache_path is not None:
        raise ValueError("a streamed identity cache is either a path or "
                         "declared bytes, never both")

    config = getattr(runner.model, "config", None)
    config_dict = config.to_dict() if hasattr(config, "to_dict") else {}
    if "_name_or_path" in config_dict:
        # The multi-shard staging workaround loads the model from a fresh
        # mkdtemp copy each launch, so the loaded config's _name_or_path is
        # a random per-launch path; keying the identity on it makes every
        # relaunch refuse its own journal ("identity mismatch ... refusing
        # reuse or recompute"). The shard digests below are the real
        # identity — pin the path field to the caller's canonical source.
        config_dict["_name_or_path"] = str(source_model)
    mapping = {
        str(live): str(checkpoint)
        for live, checkpoint in sorted(runner.context.weight_ckpt.items())
    }
    owner = getattr(runner.context, 'source_authentication', None)
    if getattr(owner, 'is_qualified_original_material', False):
        if any(value is not None for value in (identity_cache_path, identity_cache_bytes, digest_cache_path)):
            raise RuntimeError('original model identity accepts no legacy stat identity/cache inputs')
        return _original_streamed_identity(runner, str(source_model), config_dict, mapping, owner)
    row_files = getattr(runner.context, "row_files", ())
    allow_stat_drift = dev_mode_enabled() and not row_files
    if row_files:
        binding = getattr(runner.model, "_prismaquant_ngram_source", {})
        digest_cache_path = digest_cache_path or Path(binding.get("directory", source_model)) / "source-digest-cache.json"
        refuse_uncovered = refuse_uncovered or "stage the source digest cache before pricing a file-backed embedding"
    runner_shard_paths = {
        Path(path).resolve()
        for path in runner.context.weight_shard.values()
    }
    checkpoint_weight_map, checkpoint_shard_paths = (
        _local_checkpoint_shards(source_model)
    )
    shard_paths = sorted(
        runner_shard_paths | set(checkpoint_shard_paths or ()), key=str
    )
    if not shard_paths:
        raise RuntimeError(
            "streamed model identity found no source checkpoint shards"
        )
    fingerprints = [
        _streamed_identity_stat_fingerprint(path) for path in shard_paths
    ]
    cache_path = Path(identity_cache_path) if identity_cache_path else None
    cached: dict[str, object] | None = None
    cached_identity: dict[str, object] | None = None
    have_cache = identity_cache_bytes is not None or (
        cache_path is not None and cache_path.is_file())
    if have_cache:
        cached, cached_identity = _read_streamed_model_identity_cache(
            cache_path if cache_path is not None
            else Path("<declared identity cache>"),
            source_model=str(source_model), raw=identity_cache_bytes,
        )
        stored = cached.get("fingerprints")
        reuse = (
            [stat_fingerprint_reuse(live, old)
             for live, old in zip(fingerprints, stored, strict=True)]
            if isinstance(stored, list) and len(stored) == len(fingerprints)
            else [None]
        )
        reusable = None not in reuse
        dev = dev_mode_enabled()
        metadata_reusable = (allow_stat_drift and isinstance(stored, list)
            and len(stored) == len(fingerprints)
            and all(_well_formed_fingerprint(row) for row in stored)
            and {row['path'] for row in stored} == {row['path'] for row in cached_identity['shards']}
            and {Path(row['path']).name for row in cached_identity['shards']}
                == {path.name for path in shard_paths})
        if reusable or metadata_reusable:
            running_raw = canonical_json(config_dict, where='streamed model config')
            raw_matches = cached_identity.get('config') == running_raw
            semantic_matches = (canonical_streamed_model_semantic_config(cached_identity.get('config'))
                                == canonical_streamed_model_semantic_config(config_dict))
            if ((raw_matches or dev and semantic_matches)
                    and cached_identity.get('weight_map') == mapping
                    and cached_identity.get('checkpoint_weight_map') == checkpoint_weight_map):
                seal_check('source stat metadata', stored, fingerprints,
                    where='streamed model identity', same=(stored == fingerprints) if dev else reusable)
                seal_check('source config provenance', cached_identity.get('config'), running_raw,
                           where='streamed model identity')
                return {**cached_identity, **dev_stamp(timestamped=False)} if dev else cached_identity

    # A schema-valid old cache may cover only the executable decoder shards.
    # Certified reuse requires the original stat match. Dev reuse retains
    # recorded digests across metadata drift and hashes only genuinely new
    # source shards not covered by either existing cache.
    reusable_sha: dict[str, str] = {}
    mutated_paths: list[str] = []
    recorded_by_path = {str(fp['path']): fp for fp in fingerprints}
    stat_drift = []
    cached_shard_by_path = {}
    if cached is not None and cached_identity is not None:
        cached_fingerprints = cached.get("fingerprints")
        cached_shards = cached_identity.get("shards")
        if isinstance(cached_fingerprints, list) and isinstance(
            cached_shards, list
        ):
            cached_fp_by_path = {
                str(row.get("path")): row
                for row in cached_fingerprints
                if isinstance(row, dict) and isinstance(row.get("path"), str)
            }
            cached_shard_by_path = {
                str(row.get("path")): row
                for row in cached_shards
                if isinstance(row, dict) and isinstance(row.get("path"), str)
            }
            for fingerprint in fingerprints:
                path_key = str(fingerprint["path"])
                prior_fp = cached_fp_by_path.get(path_key)
                prior_shard = cached_shard_by_path.get(path_key)
                if prior_fp is None or prior_shard is None:
                    continue
                reuse = stat_fingerprint_reuse(fingerprint, prior_fp)
                if reuse is None and not (allow_stat_drift and _well_formed_fingerprint(prior_fp)):
                    mutated_paths.append(path_key)
                    continue
                if (isinstance(prior_shard, dict)
                        and prior_shard.get('size') == prior_fp.get('size')
                        and is_sha256hex(str(prior_shard.get('sha256', '')).lower())):
                    reusable_sha[path_key] = str(prior_shard['sha256']).lower()
                    if reuse is None:
                        recorded_by_path[path_key] = prior_fp
                        stat_drift.append({'recorded': prior_fp, 'running': fingerprint})
        if stat_drift:
            seal_check('source stat metadata', [row['recorded'] for row in stat_drift],
                [row['running'] for row in stat_drift], where='partial streamed model identity')
    seeded = 0
    if digest_cache_path is not None:
        pending = [fingerprint for fingerprint in fingerprints
                   if str(fingerprint["path"]) not in reusable_sha]
        seed = _read_source_checkpoint_digest_cache(Path(digest_cache_path))
        for fingerprint, entry in zip(
                pending, _digest_cache_entries(seed, pending, current_bytes=bool(row_files)), strict=True):
            if entry is not None:
                path_key = str(fingerprint['path'])
                reusable_sha[path_key] = str(entry['sha256'])
                if not stat_fingerprint_reusable(fingerprint, entry['fingerprint']):
                    recorded_by_path[path_key] = entry['fingerprint']
                seeded += 1
    uncovered = [
        (str(fingerprint["path"]), int(fingerprint["size"]))
        for fingerprint in fingerprints
        if str(fingerprint["path"]) not in reusable_sha
    ]
    if uncovered and refuse_uncovered is not None:
        raise RuntimeError(
            f"source identity would hash {sum(size for _, size in uncovered)} "
            f"bytes across {len(uncovered)} shard(s) (first: "
            f"{uncovered[0][0]}) inside this pass: neither the identity cache "
            f"{cache_path} nor the digest cache {digest_cache_path} covers "
            f"them; {refuse_uncovered}")
    if uncovered and dev_mode_enabled():
        # The digests key every cache, so uncovered shards are hashed below in
        # both modes (PQ #1147): dev mode only says so, loudly.
        if not have_cache and not seeded:
            total_live = sum(
                int(fingerprint["size"]) for fingerprint in fingerprints)
            where = (f"at the declared {cache_path}" if cache_path is not None
                     else "with none declared")
            dev_warning(
                f"source rehash of {total_live} bytes: no usable identity "
                f"cache {where}; hashing every shard now")
        else:
            total = sum(size for _, size in uncovered)
            new_paths = [path for path, _ in uncovered
                         if path not in mutated_paths]
            dev_warning(
                f"source rehash of {total} bytes across {len(uncovered)} "
                f"shard(s) ({len(mutated_paths)} mutated, {len(new_paths)} "
                f"new; first: {uncovered[0][0]}): the declared cache "
                f"{cache_path} does not cover them; hashing them now")

    # Uncovered shards go through the one source hasher, in parallel over the
    # admitted CPUs. This loop used to hash them one at a time in the main
    # thread: 253 MB/s over NFS, about 42 min for GLM-5.3 (PQ #1363).
    misses = [(path, fingerprint)
              for path, fingerprint in zip(shard_paths, fingerprints, strict=True)
              if str(path.resolve()) not in reusable_sha]
    indexes = {path: SafetensorsSpanDigests(fp['size']) for path, fp in misses} if cache_path else {}
    token = _source_span_indexes.set(indexes)
    try:
        hashes = _hash_source_shards(misses)
    finally:
        _source_span_indexes.reset(token)
    for (path, _), digest in zip(misses, hashes, strict=True):
        reusable_sha[str(path.resolve())] = digest
    shards: list[dict[str, object]] = []
    for path in shard_paths:
        path_key = str(path.resolve())
        fingerprint = recorded_by_path[path_key]
        digest = reusable_sha[path_key]
        shards.append({
            "path": path_key,
            "size": int(fingerprint["size"]),
            "sha256": digest,
        })
    identity = _streamed_identity_record(
        config_dict=config_dict, mapping=mapping, shards=shards,
        checkpoint_weight_map=checkpoint_weight_map, source_model=source_model,
        resolved_commit=getattr(config, "_commit_hash", None))
    if cache_path is not None:
        from prismaquant.cost_stage_checkpoint import atomic_write_bytes

        span_proofs = {str(path.resolve()): index.record() for path, index in indexes.items()}
        atomic_write_bytes(
            cache_path,
            DIRECT_UTF8_INDENT2_STRICT.encoded(
                {
                    "schema": STREAMED_MODEL_IDENTITY_CACHE_SCHEMA,
                    "source": str(source_model),
                    "fingerprints": [recorded_by_path[str(path.resolve())] for path in shard_paths],
                    "identity": identity,
                    "shard_tensor_digests_origin": TENSOR_INDEX_ORIGIN,
                    "shard_tensor_digests": {key: value for key, value in span_proofs.items() if value},
                }
            ),
        )
    return {**identity, **dev_stamp(timestamped=False)} if dev_mode_enabled() else identity


def canonical_streamed_model_semantic_config(
    config: object,
    *,
    where: str = "streamed model config",
) -> dict[str, object]:
    """Return config semantics without host/runtime provenance fields.

    ``PretrainedConfig.to_dict()`` records the path it was loaded from and the
    installed Transformers version.  A text-only staging directory therefore
    makes two executions of the same checkpoint byte-distinct.  Those values
    remain in the v1 host-local identity for backward compatibility, but they
    cannot participate in a cross-host content join.  Strip them recursively
    so composed configs cannot reintroduce the same provenance below the top
    level.
    """
    from prismaquant.cost_stage_checkpoint import canonical_json

    canonical = canonical_json(config, where=where)
    if not isinstance(canonical, dict):
        raise RuntimeError(f"{where} must be a JSON mapping")

    def _strip(value: object) -> object:
        if isinstance(value, dict):
            return {
                str(key): _strip(item)
                for key, item in value.items()
                if key not in _STREAMED_MODEL_CONFIG_PROVENANCE_FIELDS
            }
        if isinstance(value, list):
            return [_strip(item) for item in value]
        return value

    stripped = _strip(canonical)
    assert isinstance(stripped, dict)
    return stripped


def live_streaming_runner_config(source_model: str | Path) -> dict[str, object]:
    """Derive the live checkpoint config exactly as the streaming runner does.

    Profile-gated staging, offline ``AutoConfig`` load, then the real meta
    skeleton: the same three calls ``_build_streaming_context`` makes before
    materializing weights (``prismaquant/streaming_model.py``).  Sharing that
    derivation -- rather than normalizing after the fact -- is what keeps
    this validator bound to the config the runner actually runs:

    - a multimodal-skeleton family (``glm5_next``) runs the umbrella config,
      so a hardcoded text-only derivation can never agree with its cache;
    - the model constructor applies config defaults (measured: nested
      ``text_config.dtype`` resolves ``"bfloat16"`` at load and ``null``
      after construction), so stopping at ``AutoConfig`` also disagrees.

    Meta tensors only: no weight payload is read, no device is touched, and
    ``attn_implementation`` is left at the context default (measured to not
    affect the derived config).  Raises on any failure; callers report it
    fail-closed.
    """
    from prismaquant.model_profiles import detect_profile
    from prismaquant.sensitivity_probe import stage_multimodal, stage_text_only
    from prismaquant.streaming_model import (
        build_streaming_skeleton, load_streaming_auto_config,
    )

    source = str(source_model)
    profile = detect_profile(source)
    if profile.requires_multimodal_skeleton():
        staged = stage_multimodal(source)
        multimodal = True
    else:
        staged = stage_text_only(source)
        multimodal = False
    config = load_streaming_auto_config(source, staged, local_files_only=True, trust_remote_code=profile.trust_remote_code)
    skeleton = build_streaming_skeleton(config, multimodal=multimodal)
    config_dict = skeleton.config.to_dict()
    if not isinstance(config_dict, dict):
        raise TypeError("streaming runner config is not a mapping")
    return config_dict


def validate_cached_streamed_model_identity(
    source_model: str | Path,
    identity_cache_path: str | Path,
    *,
    require_complete_checkpoint: bool = True,
) -> dict[str, object]:
    """Validate a cached full-checkpoint identity without rereading weights.

    Exact per-shard SHA-256 values remain valid only while every mutation-
    sensitive stat fingerprint matches.  For a local indexed checkpoint the
    validator also requires coverage of the complete index shard set (not just
    the decoder shards loaded by a calibration runner) and binds the complete
    tensor-to-shard map.  This is the cheap, fail-closed handoff used before a
    large streaming export.
    """
    source = str(source_model)
    cache_path = Path(identity_cache_path)
    cached, identity = _read_streamed_model_identity_cache(
        cache_path, source_model=source
    )
    fingerprint_by_path, shard_by_path = _streamed_cache_shard_records(
        cached, identity, where=f"streamed model identity cache {cache_path}")

    checkpoint_weight_map, checkpoint_paths = _local_checkpoint_shards(source)
    if require_complete_checkpoint:
        if checkpoint_paths is None:
            raise RuntimeError(
                "complete streamed model identity validation requires a local "
                "safetensors checkpoint"
            )
        expected_paths = {str(path.resolve()) for path in checkpoint_paths}
        if set(shard_by_path) != expected_paths:
            missing = sorted(expected_paths - set(shard_by_path))
            extra = sorted(set(shard_by_path) - expected_paths)
            raise RuntimeError(
                "streamed model identity does not cover the complete source "
                f"checkpoint: missing={missing[:8]}, extra={extra[:8]}"
            )
        if checkpoint_weight_map is not None and identity.get(
            "checkpoint_weight_map"
        ) != checkpoint_weight_map:
            raise RuntimeError(
                "streamed model identity tensor-to-shard map differs from the "
                "current source checkpoint index"
            )

    # The shard/index fingerprints above do not cover config.json.  Recreate
    # the live Transformers config through the same derivation the streaming
    # runner uses (profile-gated staging plus the meta skeleton, which applies
    # constructor defaults) and compare its semantic JSON to the config carried
    # by the cached content identity.  `_name_or_path` is host-local provenance
    # and `transformers_version` belongs to the separately pinned runtime image;
    # neither is model semantics.  All other fields must agree exactly, so a
    # same-shape change such as rope scaling cannot reuse old source hashes.
    try:
        config_path = Path(source) / "config.json"
        config_before = _streamed_identity_stat_fingerprint(config_path)
        live_config = canonical_streamed_model_semantic_config(
            live_streaming_runner_config(source),
            where="live streamed model config",
        )
        cached_config = canonical_streamed_model_semantic_config(
            identity.get("config"), where="cached streamed model config",
        )
        if not isinstance(live_config, dict) or not isinstance(
            cached_config, dict
        ):
            raise TypeError("streamed model config is not a mapping")
        config_after = _streamed_identity_stat_fingerprint(config_path)
    except Exception as exc:
        raise RuntimeError(
            "streamed model identity cannot validate the live source config"
        ) from exc
    # The config bytes were just read to derive the live semantic identity; a
    # change during that read is a torn snapshot (partial data), not a seal.
    if config_before != config_after:
        raise RuntimeError(
            "streamed model identity source config changed while validating"
        )
    if live_config != cached_config:
        changed = sorted(
            key for key in set(live_config) | set(cached_config)
            if live_config.get(key) != cached_config.get(key)
        )
        raise RuntimeError(
            "streamed model identity live config differs from its cached "
            f"content identity: changed={changed[:12]}"
        )

    for path_key, expected in fingerprint_by_path.items():
        path = Path(path_key)
        if not path.is_file():
            raise RuntimeError(
                f"streamed model identity source shard is missing: {path}"
            )
        observed = _streamed_identity_stat_fingerprint(path)
        shard = shard_by_path[path_key]
        # Internal recorded byte length is data consistency, not run provenance.
        if shard.get('size') != expected.get('size'):
            raise RuntimeError(f'streamed model identity shard size disagrees for {path}')
        reuse = stat_fingerprint_reuse(observed, expected)
        seal_check('source shard stat metadata', expected, observed, where=str(path),
            same=reuse is not None,
            refusal=lambda: RuntimeError('streamed model identity source shard stat drifted; refusing '
                                         f'cached content SHA for {path}'))
    return identity
