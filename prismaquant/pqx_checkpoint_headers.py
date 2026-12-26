"""Header and marker inspection for PQX checkpoint directories without release-writer dependencies."""
from __future__ import annotations

import os

from .digests import bytes_sha256hex
from .pqx_spec import MUL1_MARKER_BYTES, is_ring_sidecar
from .safetensors_header import read_descriptor_header, safetensors_header_spans

OPEN_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)


def read_checkpoint_headers(directory):
    """``(shard_headers, marker_bytes_map, data_starts_by_file, file_sizes)`` of one checkpoint directory.

    Only header bytes and the four bytes of each ``.mul1`` or ``.urtq1`` marker are read. ``shard_headers`` has the form
    ``validate_strict_exllamav3_1_7`` takes. Ring sidecars are not model shards. Symlinks, other files, gaps in the
    shard series and keys in two shards are refused.
    """
    shards, markers, starts, sizes, owner = {}, {}, {}, {}, {}
    dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        names = sorted(name for name in os.listdir(dir_fd) if name.endswith(".safetensors"))
        model = [name for name in names if not is_ring_sidecar(name)]
        if not model or model != ["model.safetensors"] and model != [
                f"model-{i:05}-of-{len(model):05}.safetensors" for i in range(1, len(model) + 1)]:
            raise ValueError(f"{directory}: unexpected safetensors files {model}")
        for name in names:
            try:
                fd = os.open(name, OPEN_FLAGS, dir_fd=dir_fd)
            except OSError as error:
                raise ValueError(f"{name} is not a regular file") from error
            try:
                blob = []
                header, start, size = read_descriptor_header(fd, consume=lambda _, raw: blob.append(raw))
                safetensors_header_spans(blob[0], data_bytes=size - start, where=name)
                meta = header.pop("__metadata__", None)
                for key, record in header.items():
                    if owner.setdefault(key, name) != name:
                        raise ValueError(f"tensor {key} is in both {owner[key]} and {name}")
                    if key.endswith((".mul1", ".urtq1")):
                        begin, end = record["data_offsets"]
                        markers[key] = os.pread(fd, min(end - begin, MUL1_MARKER_BYTES), start + begin)
            finally:
                os.close(fd)
            shards[name] = dict(header_len=start - 8, data_size=size - start, tensors=header, header_sha256=bytes_sha256hex(blob[0]))
            if meta is not None:
                shards[name]["__metadata__"] = meta
            starts[name], sizes[name] = start, size
    finally:
        os.close(dir_fd)
    return shards, markers, starts, sizes
