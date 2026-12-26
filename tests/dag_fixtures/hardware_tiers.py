"""Extracted fixtures from tests/test_hardware_tiers.py (auto-split to avoid test-to-test imports)."""

import os
from types import SimpleNamespace
from prismaquant import hardware_tiers, perturbed_x_cache


def mount_table(monkeypatch, tmp_path, mounts):
    """Each directory of ``mounts`` is its own mount ``(fstype, options)``; every other directory is on ext4."""
    rows = ["1 0 8:1 / / rw - ext4 /dev/root rw"]
    rows += [f"{100 + i} 1 0:{100 + i} / {path} rw,relatime - {fstype} host:/src {options}"
             for i, (path, (fstype, options)) in enumerate(mounts.items())]
    table = tmp_path / "mountinfo"
    table.write_text("\n".join(rows) + "\n")
    ids = {os.path.realpath(path): 100 + i for i, path in enumerate(mounts)}
    monkeypatch.setattr(perturbed_x_cache, "MOUNTINFO", table)
    def mount_id(fd):  # of an open directory, or of the unnamed file that a store made in it
        place = os.readlink(f"/proc/self/fd/{fd}")
        return ids.get(place, ids.get(os.path.dirname(place), 1))
    monkeypatch.setattr(perturbed_x_cache, "descriptor_mount_id", mount_id)


def no_device(cpu_bytes, device_bytes):
    """A guard that refuses each device plane and admits the host bytes of a directory's staging buffers."""
    return not device_bytes


def fake_disk_usage(monkeypatch, disks):
    """Track ``shutil.disk_usage`` as each ``ExactCotangentScratch`` preallocates on open and frees on close."""
    state = {str(path): spec if isinstance(spec, list) else list(spec) for path, spec in disks.items()}
    monkeypatch.setattr(hardware_tiers.shutil, "disk_usage",
                        lambda p: SimpleNamespace(free=state[str(p)][0], total=state[str(p)][1]))
    real = perturbed_x_cache.ExactCotangentScratch

    def scratch(records, *, directory, **kwargs):
        store = real(records, directory=directory, **kwargs)
        key, size, real_close, closed = str(directory), store.tensor_bytes, store.close, False
        assert os.fstat(store._file.fileno()).st_size == size
        if key in state:
            state[key][0] -= size

            def close():
                nonlocal closed
                try:
                    return real_close()
                finally:
                    if not closed:
                        closed = True
                        state[key][0] += size

            store.close = close
        return store

    monkeypatch.setattr(perturbed_x_cache, "ExactCotangentScratch", scratch)
    return state


def record_scratch_homes(monkeypatch):
    homes, real = [], perturbed_x_cache.ExactCotangentScratch
    def scratch(records, *, directory, **kwargs):
        homes.append(directory)
        return real(records, directory=directory, **kwargs)
    monkeypatch.setattr(perturbed_x_cache, "ExactCotangentScratch", scratch)
    return homes
