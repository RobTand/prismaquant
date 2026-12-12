"""Immutable wire packs. A root maps each format and block to one pack.

Each frame has a canonical JSON line and the role bytes in producer order.
The footer is a half-full hash table of little-endian frame offsets plus one.
Zero marks an empty slot. The pack digest covers the frames and the footer.
"""
from __future__ import annotations

from array import array
from contextlib import contextmanager
from dataclasses import dataclass
import heapq
from itertools import batched
import json
from operator import attrgetter
from pathlib import Path
from struct import Struct

from .artifact_store import SourceFence, publish_atomic, regular_file
from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, bytes_sha256hex, is_sha256hex
from .pact_wire_catalog import Wave2CRecords, catalog_record, catalog_roles

_SCHEMA = "prismaquant.sharded_catalog.v1"
_ROOT_LIMIT = 1 << 20
_FRAME_LIMIT = 8 << 20
_SLOT = Struct("<Q")


def _catalog_name(value):
    if type(value) is not str or not value:
        raise ValueError("invalid catalog key")
    return value


def _wire_cell(fmt, unit, record, reframed):
    cell = {fmt: {unit: record}}
    if reframed:
        return Wave2CRecords(dict(schema="pact.lfm2_moe.wave2c.shared_export_cache.v1", catalog=cell))
    return cell


def _unit_hash(unit):
    return int(codec.sha256(unit)[:16], 16)


def _wire_pack(fmt, records, read_role, index, reframed):
    position, previous = 0, ""
    for unit, record in records:
        if _catalog_name(unit) <= previous:
            raise ValueError("duplicate or unordered catalog unit")
        previous = unit
        line = codec.encoded([unit, record, reframed]) + b"\n"
        if len(line) > _FRAME_LIMIT:
            raise ValueError("oversized catalog frame")
        # Give callbacks detached receipts. They cannot change a later role's binding.
        _, snapshot, _ = json.loads(line)
        roles = catalog_roles(_wire_cell(fmt, unit, snapshot, reframed), fmt, unit)
        index.extend((_unit_hash(unit), position + 1))
        yield line
        position += len(line)
        for role in roles:
            size, digest = role["blob_bytes"], role["blob_sha256"]
            chunks = read_role(role)
            sha = IncrementalSha256()
            for chunk in (chunks,) if isinstance(chunks, bytes) else chunks:
                size -= len(chunk)
                if size < 0:
                    raise ValueError("wire exceeds its declared length")
                sha.update(chunk)
                yield chunk
                position += len(chunk)
            if size or sha.hexdigest() != digest:
                raise ValueError("wire length or SHA-256 differs from role")
    if not index:
        raise ValueError("empty catalog shard")
    table = bytearray(len(index) * _SLOT.size)
    for key, offset in batched(index, 2):
        slot = key % len(index)
        while _SLOT.unpack_from(table, slot * _SLOT.size)[0]:
            slot = (slot + 1) % len(index)
        _SLOT.pack_into(table, slot * _SLOT.size, offset)
    yield bytes(table)


class ShardedCatalogWriter:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._shards = {}

    def add_shard(self, fmt: str, block: str, records, *, read_role):
        """Stream sorted (unit, record) pairs. read_role returns bytes or a byte iterator."""
        self._shards[fmt, block] = self._shard_ref(fmt, block, records, read_role, False)

    def _shard_ref(self, fmt, block, records, read_role, reframed):
        key = _catalog_name(fmt), _catalog_name(block)
        if key in self._shards:
            raise ValueError("duplicate catalog shard")
        index = array("Q")
        pin = publish_atomic(self.directory, _wire_pack(fmt, records, read_role, index, reframed))
        return [pin["sha256"], pin["byte_count"], len(index) // 2]

    def import_wire_catalog(self, block, catalog, *, read_role):
        """Import one legacy block. Keep alias validation and the original receipt fields."""
        pending = {}
        for fmt, group in catalog.items():
            rows = ((unit, catalog_record(catalog, fmt, unit)) for unit in sorted(group))
            pending[fmt, block] = self._shard_ref(fmt, block, rows, read_role, isinstance(catalog, Wave2CRecords))
        self._shards.update(pending)

    def finish(self) -> dict:
        """Publish the root last. The returned pin authenticates this exact snapshot."""
        shards = {}
        for (fmt, block), ref in self._shards.items():
            shards.setdefault(fmt, {})[block] = ref
        raw = codec.encoded(dict(schema=_SCHEMA, shards=shards))
        if not shards or len(raw) >= _ROOT_LIMIT:
            raise ValueError("empty or oversized catalog root")
        return publish_atomic(self.directory, raw)


@dataclass(frozen=True)
class RoleExtent:
    path: Path
    offset: int
    length: int
    sha256: str

    def read(self) -> bytes:
        """Return only the authenticated bytes of this role."""
        with regular_file(self.path) as stream:
            stream.seek(self.offset)
            raw = stream.read(self.length)
        if len(raw) != self.length or bytes_sha256hex(raw) != self.sha256:
            raise ValueError("wire extent length or SHA-256 differs")
        return raw


@dataclass(frozen=True)
class CatalogEntry:
    key: tuple[str, str, str]
    record: dict | list
    extents: tuple[RoleExtent, ...]
    reframed: bool

    def export_wire_catalog(self) -> dict:
        """Expose one legacy catalog cell without collecting the campaign."""
        fmt, _, unit = self.key
        return _wire_cell(fmt, unit, self.record, self.reframed)


def _wire_frame(stream, path, fmt, block, end):
    line = stream.readline(_FRAME_LIMIT + 1)
    if len(line) > _FRAME_LIMIT or not line.endswith(b"\n"):
        raise ValueError("invalid catalog frame length")
    unit, record, reframed = json.loads(line)
    if type(reframed) is not bool or codec.encoded([unit, record, reframed]) + b"\n" != line:
        raise ValueError("noncanonical catalog frame")
    offset = stream.tell()
    extents = []
    for role in catalog_roles(_wire_cell(fmt, unit, record, reframed), fmt, unit):
        extents.append(RoleExtent(path, offset, role["blob_bytes"], role["blob_sha256"]))
        offset += role["blob_bytes"]
    if offset > end:
        raise ValueError("wire extent crosses index")
    stream.seek(offset)
    return CatalogEntry((fmt, block, _catalog_name(unit)), record, tuple(extents), reframed)


class ShardedCatalogReader:
    """Authenticate each pack on first access. Keep only its stat fence for later lookups."""

    def __init__(self, directory: Path, pin: dict):
        self.directory = Path(directory)
        digest = pin["sha256"]
        if not is_sha256hex(digest) or pin["path"] != digest:
            raise ValueError("invalid catalog pin")
        with regular_file(self.directory / digest) as stream:
            raw = stream.read(_ROOT_LIMIT)
        if (len(raw) >= _ROOT_LIMIT or len(raw) != pin["byte_count"]
                or bytes_sha256hex(raw) != digest):
            raise ValueError("catalog root length or SHA-256 differs")
        root = json.loads(raw)
        if (not isinstance(root, dict) or root.keys() != {"schema", "shards"}
                or root["schema"] != _SCHEMA or codec.encoded(root) != raw
                or not isinstance(root["shards"], dict) or not root["shards"]):
            raise ValueError("invalid catalog root")
        self._shards = {}
        self._verified = {}
        for fmt, blocks in root["shards"].items():
            if not isinstance(blocks, dict) or not blocks:
                raise ValueError("invalid format")
            for block, (digest, size, count) in blocks.items():
                if (not is_sha256hex(digest) or type(size) is not int or type(count) is not int
                        or not 0 < 2 * count * _SLOT.size < size < 1 << 63):
                    raise ValueError("invalid pack reference")
                self._shards[_catalog_name(fmt), _catalog_name(block)] = digest, size, count

    @contextmanager
    def _pack_stream(self, fmt, block):
        digest, size, count = self._shards[fmt, block]
        path = self.directory / digest
        with regular_file(path) as stream:
            fence = self._verified.get((fmt, block))
            if fence is None:
                fence = SourceFence.from_stream(path, stream)
                if fence.sha256 != digest or fence.signature[2] != size:
                    raise ValueError("catalog shard length or SHA-256 differs")
                self._verified[fmt, block] = fence
            fence.check_stat(path, stream)
            stream.seek(0)
            yield stream, path, size - 2 * count * _SLOT.size, count
            fence.check_stat(path, stream)

    def lookup(self, fmt: str, block: str, unit: str) -> CatalogEntry:
        """Probe the on-disk index in expected constant time after pack authentication."""
        with self._pack_stream(fmt, block) as (stream, path, end, count):
            slot = _unit_hash(_catalog_name(unit)) % (2 * count)
            for _ in range(count + 1):
                stream.seek(end + slot * _SLOT.size)
                offset, = _SLOT.unpack(stream.read(_SLOT.size))
                if not offset:
                    raise KeyError((fmt, block, unit))
                if offset > end:
                    raise ValueError("invalid frame offset")
                stream.seek(offset - 1)
                entry = _wire_frame(stream, path, fmt, block, end)
                if entry.key[2] == unit:
                    return entry
                slot = (slot + 1) % (2 * count)
            raise ValueError("invalid catalog index")

    def __iter__(self):
        for fmt, block in self._shards:
            with self._pack_stream(fmt, block) as (stream, path, end, count):
                previous = ""
                for _ in range(count):
                    row = _wire_frame(stream, path, fmt, block, end)
                    if row.key[2] <= previous:
                        raise ValueError("duplicate or unordered catalog unit")
                    previous = row.key[2]
                    self._verified[fmt, block].check_stat(path, stream)
                    yield row
                if stream.tell() != end:
                    raise ValueError("catalog frame count differs")


def stream_join_catalog_shards(readers):
    """Merge authenticated catalogs in (format, block, unit) order. Each key has one owner."""
    readers = tuple(readers)
    if not readers or not all(isinstance(reader, ShardedCatalogReader) for reader in readers):
        raise ValueError("expected pinned catalog readers")
    previous = None
    for row in heapq.merge(*readers, key=attrgetter("key")):
        if previous is not None:
            if row.key == previous.key:
                raise ValueError(f"duplicate catalog key {row.key}")
            yield previous
        previous = row
    if previous is not None:
        yield previous
