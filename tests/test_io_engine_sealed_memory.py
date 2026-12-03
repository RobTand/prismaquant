"""Check when the stream and its consumer release their sealed mappings."""
from __future__ import annotations

import os
from dataclasses import replace
from itertools import count
from pathlib import Path

import pytest

from prismaquant import io_buffers, io_engine

from cgroup_readings import renders


def test_freed_read_ahead_leaves_the_committed_reading(tmp_path, monkeypatch):
    monkeypatch.delenv("PRISMAQUANT_STAGED_MANIFEST", raising=False)
    cache, keys, each = renders(tmp_path, 4, (16, 16))
    prefix = f"pq-sealed-{tmp_path.name}-"
    serial = count()
    create = io_buffers._create_memfd
    labels = {}
    decoded = {}
    offsets = {}

    def create_labelled(_name, flags):
        label = f"{prefix}{next(serial)}"
        fd = create(label, flags)
        labels[os.fstat(fd).st_ino] = label
        return fd

    def observe(entry):
        def decode(raw, receipt, staged):
            with os.fdopen(raw.dup_sealed_fd(), "rb") as held:
                # The open descriptor identifies the label for this decode.
                decoded[entry.key] = labels[os.fstat(held.fileno()).st_ino]
                held.seek(7)
                result = entry.decoder(raw, receipt, staged)
                offsets[entry.key] = held.tell()
            return result

        return replace(entry, decoder=decode)

    def live_labels():
        rows = Path("/proc/self/maps").read_text().splitlines()
        names = [fields[5] for row in rows if len(fields := row.split(maxsplit=6)) > 5]
        return {name for name in names if name.startswith(f"/memfd:{prefix}")}

    entries = [observe(entry) for group, members in enumerate((keys[:2], keys[2:]))
               for entry in cache.retained_read_entries(members, group=group)]
    # Limit each worker to one read in flight and five archive charges.
    budget = io_engine.FixedBudget(buffer_bytes=each, headroom=5 * each)
    monkeypatch.setattr(io_buffers, "_create_memfd", create_labelled)
    with io_engine.read_stream(entries, budget=budget) as stream:
        with stream._cond:
            assert stream._cond.wait_for(
                lambda: not stream._active and not stream._gating, timeout=60
            ), "read-ahead did not finish"
        with stream.paused():
            assert stream.held_actual_bytes() == 4 * each
            assert offsets == dict.fromkeys(keys, 7)
            mapped = [f"/memfd:{decoded[key]}" for key in keys]
            assert len(set(mapped)) == len(keys)
            assert live_labels() == set(mapped)
            assert stream.reclaim(each) == each
            assert live_labels() == set(mapped[:3])

            delivered = stream.take(0)
            assert [item.entry.key for item in delivered] == keys[:2]
            assert all(item.value.eq(index).all() for index, item in enumerate(delivered))
            assert live_labels() == set(mapped[:3])
            del delivered
            assert live_labels() == {mapped[2]}
            stream.release()
            stream.close()
            assert not live_labels()


def test_private_file_view_rejects_length_past_file_end(tmp_path):
    from prismaquant.io_buffers import private_file_view

    path = tmp_path / "short.bin"
    path.write_bytes(b"abcd")
    with path.open("rb") as handle:
        with pytest.raises(ValueError, match="exceeds file size"):
            private_file_view(handle.fileno(), 8)
