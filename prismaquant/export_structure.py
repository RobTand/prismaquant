"""Offline safetensors structure diagnostic; NOT content/serving qualification.

Run on an inactive export with ``python -m prismaquant.export_structure DIR``.
The export diagnostic reads only the index and headers of flat, regular files.
The existing PQ environment is required by package initialization; this module
itself uses stdlib and shipcard's shared header validation only.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
from itertools import chain
import os
from pathlib import Path
import stat

from .shipcard import (
    _MAX_SAFETENSORS_HEADER_BYTES,
    _content_stat,
    _strict_json_object,
    safetensors_header_spans,
)
from .digests import (
    DIRECT_ASCII_SPACED_LAX, FILE_BLOCK_BYTES, INSERTION_ASCII_SPACED_LAX,
    bytes_sha256hex, chunks_sha256hex, is_sha256hex,
)
from .source_read_plan import safetensors_prefix_length


def _regular_stat(path: Path) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{path}: expected a regular file (no symlinks)")
    return info


def _read_metadata(path: Path, *, shard: bool, sha256: str | None = None) -> tuple[bytes, int, dict]:
    """Read bounded metadata. Only a pinned intake reads the remaining bytes."""
    before = _content_stat(_regular_stat(path))
    with path.open("rb", buffering=0) as handle:
        if _content_stat(os.fstat(handle.fileno())) != before:
            raise ValueError(f"{path}: changed before metadata read")
        length = before["bytes"]
        raw_length = b""
        if shard:
            raw_length = handle.read(8)
            length = safetensors_prefix_length(
                raw_length, before["bytes"], max_bytes=_MAX_SAFETENSORS_HEADER_BYTES,
                short_error=f"{path}: truncated header length",
                range_error=lambda length: f"{path}: invalid or truncated metadata length {length}")
        elif not 0 < length <= _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"{path}: invalid or truncated metadata length {length}")
        raw = handle.read(length)
        if len(raw) != length:
            raise ValueError(f"{path}: truncated metadata")
        if sha256 is not None:
            blocks = iter(lambda: handle.read(FILE_BLOCK_BYTES), b"")
            if chunks_sha256hex(chain((raw_length, raw), blocks)) != sha256:
                raise ValueError(f"{path}: shard SHA-256 mismatch")
        if _content_stat(os.fstat(handle.fileno())) != before:
            raise ValueError(f"{path}: changed during metadata read")
    if _content_stat(_regular_stat(path)) != before:
        raise ValueError(f"{path}: changed after metadata read")
    return raw, len(raw_length) + length, before


def _read_index(path: Path) -> tuple[dict, dict, dict, str]:
    """Read the shared source and export index grammar."""
    raw, _, snapshot = _read_metadata(path, shard=False)
    payload = _strict_json_object(raw, where=str(path), parse_float=Decimal)
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{path}: expected a nonempty weight_map")
    by_shard = {}
    for tensor, name in weight_map.items():
        if not tensor or not isinstance(name, str) or not name.endswith(".safetensors") or (
            Path(name).name != name or "/" in name or "\\" in name
        ):
            raise ValueError(f"{path}: invalid tensor or shard name {tensor!r}: {name!r}")
        by_shard.setdefault(name, []).append(tensor)
    return payload, snapshot, {name: tuple(keys) for name, keys in by_shard.items()}, bytes_sha256hex(raw)


def verify_export_structure(
    artifact_dir: str | Path,
    *,
    expect_shards: int | None = None,
    index_size_basis: str | None = None,
) -> dict:
    """Check physical structure without reading or authenticating tensor data.

    ``index_size_basis`` is explicit: ``data`` compares the index total to tensor
    payload bytes; ``file`` compares it to complete shard file bytes. ``None``
    leaves that producer-dependent field unchecked. No release gates are filled.
    """
    if expect_shards is not None and (type(expect_shards) is not int or expect_shards < 1):
        raise ValueError("expect_shards must be a positive integer")
    if index_size_basis not in (None, "data", "file"):
        raise ValueError("index_size_basis must be data, file or None")
    payload, sizes = _scan_structure(Path(artifact_dir), expect_shards=expect_shards)
    file_bytes = sizes["physical_file_bytes"]
    data_bytes = sizes["physical_payload_bytes"]
    if index_size_basis is not None:
        if sizes["index_sha256"] is None:
            raise ValueError("index size comparison requires an index")
        metadata = payload.get("metadata")
        total = metadata.get("total_size") if isinstance(metadata, dict) else None
        observed = file_bytes if index_size_basis == "file" else data_bytes
        if type(total) not in (int, Decimal) or total != observed:
            raise ValueError(f"index metadata.total_size={total!r}, expected {observed} "
                             f"({index_size_basis} bytes)")
    return {
        "status": "structure_ok",
        "scope": "headers_and_index_only",
        "shards": sizes["shards"],
        "tensors": sizes["tensors"],
        "shard_file_bytes": file_bytes,
        "header_bytes": file_bytes - data_bytes,
        "tensor_data_bytes": data_bytes,
        "index_size_basis": index_size_basis,
    }


def _scan_structure(root: Path, *, expect_shards=None, allow_partial=False, rows=None, pins=None):
    """Check each shard once. Only report physical totals for a complete roster."""
    index = root / "model.safetensors.index.json"
    payload, index_sha256 = {}, None
    snapshots = {}
    # lexists also detects a dangling index symlink, which must not fall back.
    if os.path.lexists(index):
        payload, snapshots[index], by_shard, index_sha256 = _read_index(index)
    else:
        by_shard = {"model.safetensors": ()}

    expected = by_shard.keys()
    actual = {p.name for p in root.iterdir() if p.name.endswith(".safetensors")}
    complete = actual == expected
    if not complete and (not allow_partial or actual - expected or pins is not None):
        raise ValueError(f"shard roster differs: missing={sorted(expected - actual)[:5]}, "
                         f"extra={sorted(actual - expected)[:5]}")
    if expect_shards is not None and len(actual) != expect_shards:
        raise ValueError(f"expected {expect_shards} shards, found {len(actual)}")

    if pins is not None:
        if not index_sha256 or pins.get("index_sha256") != index_sha256:
            raise ValueError("size manifest index_sha256 differs from the source index")
        hashes = pins.get("shard_sha256")
        if (not isinstance(hashes, dict) or hashes.keys() != expected
                or not all(map(is_sha256hex, hashes.values()))):
            raise ValueError("size manifest requires one shard_sha256 per indexed shard")

    file_bytes = header_bytes = 0
    for name, keys in by_shard.items():
        if name not in actual:
            continue
        path = root / name
        raw, metadata_bytes, snapshots[path] = _read_metadata(
            path, shard=True, sha256=hashes[name] if pins is not None else None)
        size = snapshots[path]["bytes"]
        try:
            spans = safetensors_header_spans(raw, data_bytes=size - metadata_bytes, where=str(path))
        except TypeError as exc:
            raise ValueError(f"{path}: malformed tensor header: {exc}") from exc
        names = {tensor for _, _, tensor in spans}
        if index_sha256 is None:
            payload = {"weight_map": {tensor: name for _, _, tensor in spans}}
        elif names != set(keys):
            if extra := names.difference(keys):
                raise ValueError(f"{path}: tensor {min(extra)!r} is duplicate or not placed as indexed")
            raise ValueError(f"index tensor roster differs: missing={sorted(set(keys) - names)[:5]}")
        if rows is not None:
            header = _strict_json_object(raw, where=str(path))
            header.pop("__metadata__", None)
            rows.update(header)
        file_bytes += size
        header_bytes += metadata_bytes
    for path, before in snapshots.items():
        if _content_stat(_regular_stat(path)) != before:
            raise ValueError(f"{path}: changed during structure check")
    if {p.name for p in root.iterdir() if p.name.endswith(".safetensors")} != actual:
        raise ValueError("shard roster changed during structure check")
    if index_sha256 is None and os.path.lexists(index):
        raise ValueError("index appeared during structure check")
    return payload, {
        "index_sha256": index_sha256,
        "shards": len(expected) if payload else 0,
        "headers_read": len(actual),
        "tensors": len(payload.get("weight_map", {})),
        "physical_file_bytes": file_bytes if complete else None,
        "physical_payload_bytes": file_bytes - header_bytes if complete else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("--expect-shards", type=int)
    parser.add_argument("--index-size-basis", choices=("data", "file"),
                        help="Explicitly compare index total_size; omitted means unchecked")
    args = parser.parse_args(argv)
    try:
        result = verify_export_structure(args.artifact_dir, expect_shards=args.expect_shards,
                                         index_size_basis=args.index_size_basis)
    except (OSError, ValueError) as exc:
        print(INSERTION_ASCII_SPACED_LAX.text({"status": "structure_error", "error": str(exc)}))
        return 1
    print(DIRECT_ASCII_SPACED_LAX.text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
