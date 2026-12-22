"""CPU only, synthetic tensors. Budget two cores and 2 GiB per worker, including two writers or one child."""
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import errno
import fcntl
import hashlib
import inspect
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

from prismaquant import exl3_cache, exl3_pool, io_engine, memory_management, mount_facts
from prismaquant.exl3_encode import EncodedLinear
from prismaquant.exl3_spec import MUL1_MULTIPLIER

MARKER = torch.tensor(MUL1_MULTIPLIER - (1 << 32), dtype=torch.int32)
Tier = namedtuple("Tier", "name bytes_per_second admits rdma max_bytes host_fits", defaults=(False, float("inf"), None))


@pytest.fixture(scope="module", autouse=True)
def _cap_cache_test_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def test_cache_modules_import_without_torch_exllamav3_safetensors_or_tessera():
    subprocess.run([sys.executable, "-c", """
import sys
for name in ('torch', 'exllamav3', 'safetensors', 'numpy', 'tessera'):
    sys.modules[name] = None
from prismaquant import exl3_backend, exl3_cache, exl3_encode, exl3_header, exl3_pool
assert not any(m.startswith('prismaquant.tessera') for m in sys.modules)
"""], check=True)


def key(**changes):
    return exl3_cache.CacheKey(**dict(unit="model.layers.0.mlp.down_proj", rate=2.5, codebook="mul1", source_id="src",
                                      cal_id="cal", exl3_version="1.7.4", sigma_reg=0.025, seed=0,
                                      out_scales_mode="auto", precision="ieee_fp32") | changes)


@pytest.mark.parametrize("bad", [dict(unit=u) for u in ("", ".", "..", "../x", "a/b", "a\\b", ".hidden", "a\0b")]
                         + [dict(rate=4.0), dict(rate=True), dict(sigma_reg=0), dict(sigma_reg=float("nan")),
                            dict(sigma_reg=float("inf")), dict(seed=True), dict(codebook="mcg"), dict(cal_id=""),
                            dict(precision="bf16")])
def test_cache_key_is_strict(bad):
    with pytest.raises(ValueError):
        key(**bad)


def _valid_tensors(rate=2.5, in_pad=128, out_pad=128, *, bf16=False, bias=False):
    dtype = torch.bfloat16 if bf16 else torch.half
    name = "ext.trellis" if bf16 else "trellis"
    out = {name: torch.arange((in_pad // 16) * (out_pad // 16) * int(16 * rate), dtype=torch.int16).reshape(
        in_pad // 16, out_pad // 16, int(16 * rate)),
        "suh": torch.ones(in_pad, dtype=dtype), "svh": -torch.ones(out_pad, dtype=dtype), "mul1": MARKER}
    if bias:
        out["bias"] = torch.zeros(out_pad, dtype=torch.half)
    return out


def _other_planes(tensors):
    """The same names, shapes and dtypes with one changed scale value: an entry of equal size."""
    return dict(tensors, svh=torch.cat((tensors["svh"][:-1], tensors["svh"][-1:] * 2)))


def test_cache_publishes_once_and_reads_only_the_header(tmp_path, monkeypatch):
    assert key(sigma_reg=-0.0).text() == key(sigma_reg=0.0).text()
    cache, k = exl3_cache.Exl3Cache(tmp_path), key()
    tensors = _valid_tensors(2.5)
    assert cache.get(k) is None and cache.load_tensors(k) is None
    pin = cache.put_tensors(k, tensors, meta=dict(proxy_error=.25))
    path = tmp_path / k.path
    assert pin == dict(path="model.layers.0.mlp.down_proj/EXL3_K2P5-ieee_fp32.safetensors", size=path.stat().st_size)
    assert os.listdir(path.parent) == [path.name]
    inode = path.stat().st_ino
    assert cache.put_tensors(k, tensors, meta=dict(proxy_error=.25)) == pin and path.stat().st_ino == inode
    with pytest.raises(ValueError, match="pinned size"):
        cache.put_tensors(k, _valid_tensors(2.5, 256, 128))
    planes, before = _other_planes(tensors), path.read_bytes()
    for put in (lambda: cache.put_tensors(k, planes, meta=dict(proxy_error=.25)),
                lambda: cache.put_bytes(k, save(planes, metadata=cache.metadata(k, dict(proxy_error=.25))))):
        with pytest.raises(ValueError, match="other planes for the same EXL3 cache key"):
            put()
    assert path.read_bytes() == before
    other = key(source_id="oth")
    assert cache.get(other) is None
    with pytest.raises(ValueError, match="different EXL3 cache entry"):
        cache.put_tensors(other, tensors, meta=dict(proxy_error=.25))
    reads = []
    pread = os.pread
    monkeypatch.setattr(os, "pread", lambda fd, n, offset: reads.append(n) or pread(fd, n, offset))
    assert cache.get(k, size=pin["size"]) == pin
    header = int.from_bytes(path.read_bytes()[:8], "little")
    assert reads == [8, header] and sum(reads) < pin["size"] - 4096
    loaded, meta = cache.load_tensors(k)
    assert meta == dict(proxy_error=.25) and loaded.keys() == tensors.keys()
    assert all(torch.equal(loaded[n], t) for n, t in tensors.items())
    with pytest.raises(ValueError, match="pinned size"):
        cache.get(k, size=pin["size"] + 1)


def test_cache_hashes_no_payload(tmp_path, monkeypatch):
    source = inspect.getsource(exl3_cache)
    assert "hashlib" not in source and "sha256" not in source.lower()
    def refuse(*args, **kwargs):
        raise AssertionError("payload hashed")
    for name in ("sha256", "new", "file_digest"):
        monkeypatch.setattr(hashlib, name, refuse)
    cache, k = exl3_cache.Exl3Cache(tmp_path), key()
    pin = cache.put_tensors(k, _valid_tensors(2.5, bias=True))
    assert cache.get(k) == pin and cache.load_tensors(k)[1] is None


def test_cache_refuses_symlinks_and_corrupt_files(tmp_path):
    cache, k = exl3_cache.Exl3Cache(tmp_path / "pool"), key()
    pin = cache.put_tensors(k, _valid_tensors(2.5))
    real = tmp_path / "pool" / pin["path"]
    (tmp_path / "pool" / "linked").symlink_to(real.parent)
    with pytest.raises(ValueError, match="regular path"):
        cache.get(key(unit="linked"))
    (tmp_path / "pool" / "file").mkdir()
    (tmp_path / "pool" / "file" / real.name).symlink_to(real)
    with pytest.raises(ValueError, match="regular path"):
        cache.get(key(unit="file"))
    payload = real.read_bytes()
    dup_hdr = b'{"__metadata__":{"schema":"prismaquant.exl3_cache.v2","key":"' + key(unit="dup").text().encode().replace(b'"', b'\\"') + b'"},"mul1":{"dtype":"I32","shape":[],"data_offsets":[0,4]},"mul1":{"dtype":"I32","shape":[],"data_offsets":[0,4]}}'
    gap_hdr = b'{"__metadata__":{"schema":"prismaquant.exl3_cache.v2","key":"' + key(unit="gap").text().encode().replace(b'"', b'\\"') + b'"},"mul1":{"dtype":"I32","shape":[],"data_offsets":[4,8]}}'
    empty_hdr = b'{"__metadata__":{"schema":"prismaquant.exl3_cache.v2","key":"' + key(unit="empty_inv").text().encode().replace(b'"', b'\\"') + b'"}}'
    wrong_suffix = _valid_tensors(2.5)
    wrong_suffix["ext.trellis"] = wrong_suffix.pop("trellis")
    for unit, data in (
        ("short", payload[:-1]), ("long", payload + b"\0"), ("garbage", b"\xff" * 64),
        ("huge", (10**9).to_bytes(8, "little") + payload[8:]), ("empty", b""),
        ("schema", save(_valid_tensors(2.5), metadata=dict(schema="v0", key=key(unit="schema").text()))),
        ("wrong_rate", save(_valid_tensors(4), metadata=cache.metadata(key(unit="wrong_rate")))),
        ("missing_scales", save(dict(mul1=MARKER), metadata=cache.metadata(key(unit="missing_scales")))),
        ("wrong_suffix", save(wrong_suffix, metadata=cache.metadata(key(unit="wrong_suffix")))),
        ("dup", len(dup_hdr).to_bytes(8, "little") + dup_hdr + b"\0" * 4),
        ("gap", len(gap_hdr).to_bytes(8, "little") + gap_hdr + b"\0" * 8),
        ("empty_inv", len(empty_hdr).to_bytes(8, "little") + empty_hdr),
    ):
        (tmp_path / "pool" / unit).mkdir()
        (tmp_path / "pool" / unit / real.name).write_bytes(data)
        with pytest.raises(ValueError, match="corrupt"):
            cache.get(key(unit=unit))


def test_cache_publication_leaves_no_partial_file(tmp_path, monkeypatch):
    cache, k = exl3_cache.Exl3Cache(tmp_path), key()
    def fail(*args, **kwargs):
        raise OSError("link failed")
    monkeypatch.setattr(os, "link", fail)
    with pytest.raises(OSError, match="link failed"):
        cache.put_tensors(k, _valid_tensors(2.5))
    assert os.listdir(tmp_path / k.unit) == []
    with pytest.raises(ValueError, match="does not bind"):
        cache.put_bytes(k, save(_valid_tensors(2.5), metadata=cache.metadata(key(seed=1))))


def test_cache_accepts_bf16_ext_trellis(tmp_path):
    cache, k = exl3_cache.Exl3Cache(tmp_path), key(rate=4, quant_format="exl3_ext", scale_dtype="bf16")
    pin = cache.put_tensors(k, _valid_tensors(4, bf16=True))
    assert cache.get(k) == pin


@pytest.mark.parametrize("fields,missing", [
    (dict(rate=4.5), "extended_half_rates"), (dict(rate=7.5), "ka7_half"),
    (dict(period16_mask=0x5555), "period16_mask"), (dict(rotation=dict(sides="in_only")), "custom_rotation"),
    (dict(scale_dtype="bf16"), "bf16_scales"),
])
def test_decoder_refuses_before_read_or_transfer(tmp_path, monkeypatch, fields, missing):
    cache, k = exl3_cache.Exl3Cache(tmp_path), key(quant_format="exl3_ext", **fields)
    data = _valid_tensors(k.rate, bf16=k.scale_dtype == "bf16")
    if "trellis" in data:
        data["ext.trellis"] = data.pop("trellis")
    cache.put_tensors(k, data)

    class Stock:
        had_k = had_n = 128

        def reconstruct(self, *args):
            pytest.fail("launched an unsupported kernel")

        preapply_had_l_ = preapply_had_r_ = reconstruct

    monkeypatch.setitem(sys.modules, "exllamav3.ext", SimpleNamespace(exllamav3_ext=Stock()))
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant.exl3_lib.quantize", Stock())
    decoder = exl3_pool._exl3_decoder()
    assert decoder.EXL3_EXTENDED_CAPABILITIES == frozenset()
    monkeypatch.setattr(cache, "read_tensors", lambda *a, **kw: pytest.fail("read an unsupported wire"))
    monkeypatch.setattr(torch.Tensor, "to", lambda *a, **kw: pytest.fail("copied an unsupported wire"))
    with pytest.raises(ValueError, match=missing):
        cache.decode_linear(k, 128, 128, backend=decoder)
    with pytest.raises(ValueError, match=missing):
        exl3_pool.decode_linear_tensors(data, 128, 128, descriptor=k.descriptor, backend=decoder)


def test_pool_binds_shape_marker_and_rate_before_decode(tmp_path, monkeypatch):
    cache, k = exl3_cache.Exl3Cache(tmp_path), key(rate=3, quant_format="exl3_ext", scale_dtype="bf16")
    data = _valid_tensors(3, bf16=True)
    cache.put_tensors(k, data)
    monkeypatch.setattr(cache, "_host_buffer", lambda *_: pytest.fail("allocated for a wrong shape"))
    with pytest.raises(ValueError, match="native shape"):
        cache.load_tensors(k, shape=(129, 128))
    for change, error in ((dict(rate=3.0), "descriptor rate"), (dict(rate=2), "descriptor rate"),
                          (dict(descriptor={}), "invalid EXL3 descriptor")):
        with pytest.raises(ValueError, match=error):
            exl3_pool.decode_linear_tensors(data, 128, 128, **(dict(descriptor=k.descriptor) | change))
    with pytest.raises(ValueError, match="mul1 marker"):
        exl3_pool.decode_linear_tensors(dict(data, mul1=MARKER + 1), 128, 128, descriptor=k.descriptor)


def test_precision_scopes_the_cache_key_and_put_encoded(tmp_path):
    tf32 = EncodedLinear(tensors=_valid_tensors(3), proxy_error=0.25, scale_dtype="fp16",
                         in_features=128, out_features=128, rate=3, quant_meta={}, precision="tf32")
    cache = exl3_cache.Exl3Cache(tmp_path)
    with pytest.raises(ValueError, match="precision"):
        cache.put_encoded(key(rate=3), tf32)
    pin = cache.put_encoded(key(rate=3, precision="tf32"), tf32)
    assert pin["path"].endswith("-tf32.safetensors") and cache.get(key(rate=3)) is None


def _tiers(tmp_path, **caps):
    out = [Tier("device", float("inf"), bool)]
    for name, rate, rdma in (("unmounted", 2e10, True), ("rdma", 1.1e10, True), ("nvme0", 1.2e9, False),
                             ("nvme1", 1.2e9, False), ("nfs", 1e8, False)):
        (tmp_path / name).mkdir(parents=True)
        out.append(Tier(str(tmp_path / name), rate, bool, rdma, max_bytes=caps.get(name, float("inf"))))
    return out


def test_scratch_requires_nfs_over_rdma_on_the_open_mount(tmp_path):
    table = tmp_path / "mountinfo"
    table.write_text("1 0 8:1 / / rw - ext4 disk rw\n60 1 0:60 / / rw - nfs4 server:/data rw,proto=rdma\n")
    with pytest.raises(ValueError, match="NFS mount over RDMA"):
        mount_facts.require_scratch_root(tmp_path, rdma=True, table=table, read_mount_id=lambda fd: 1)
    assert mount_facts.require_scratch_root(tmp_path, rdma=True, table=table, read_mount_id=lambda fd: 60) == (
        tmp_path.resolve(), 60)


def test_pool_sorts_declared_bandwidth_and_pins_only_on_discrete(tmp_path):
    slow, fast = tmp_path / "slow", tmp_path / "pinned"
    slow.mkdir()
    fast.mkdir()
    tiers = [Tier(str(slow), 1e8, bool), Tier(str(fast), 1e10, bool)]
    cache = exl3_cache.Exl3Cache(tiers)
    assert cache.pin is False
    pin = cache.put_tensors(key(), _valid_tensors())
    assert (fast / pin["path"]).is_file() and not list(slow.glob("*/*"))
    assert exl3_cache.Exl3Cache([Tier("pinned", 1e11, bool), *tiers]).pin is True
    with pytest.raises(ValueError, match="duplicate EXL3 pool"):
        exl3_cache.Exl3Cache([fast, slow / ".." / "pinned"])


def test_pools_follow_bandwidth_and_skip_unmounted_rdma(tmp_path, monkeypatch):
    cache = exl3_cache.Exl3Cache(_tiers(tmp_path / "a"))
    assert [os.path.basename(p) for p, _, _ in cache.pools] == ["nvme0", "nvme1", "nfs"]
    # Both directories have the same device. Only one still has the verified mount ID.
    monkeypatch.setattr(exl3_pool, "_rdma_mount_id", lambda p: 60 if Path(p).name == "unmounted" else 61)
    monkeypatch.setattr(exl3_pool, "_pool_mount_id", lambda fd: 61)
    submitted, submit = [], io_engine.ENGINE.submit
    monkeypatch.setattr(io_engine.ENGINE, "submit", lambda fn, *a: submitted.append(fn.__name__) or submit(fn, *a))
    cache = exl3_cache.Exl3Cache(_tiers(tmp_path / "b"))
    assert [os.path.basename(p) for p, _, _ in cache.pools] == ["unmounted", "rdma", "nvme0", "nvme1", "nfs"]
    keys = [key(unit=f"layer{i}", precision=p) for i in range(4) for p in ("ieee_fp32", "tf32")]
    for k in keys:
        cache.put_tensors(k, _valid_tensors(2.5), meta=dict(precision=k.precision))
    assert {d.name for d in (tmp_path / "b").iterdir() if any(d.glob("*/*"))} == {"rdma"}
    seen = []
    loads = cache.prefetch(seen.append(k) or k for k in keys)
    first = next(loads)
    assert seen == keys[:2]
    assert [m for _, m in (first, *loads)] == [dict(precision=k.precision) for k in keys]
    assert "drain" in submitted and submitted.count("load_tensors") == len(keys)


@pytest.mark.parametrize("error", [OSError(errno.ESTALE, "stale"), ValueError("no mount ID")])
def test_unreadable_mount_id_skips_rdma(tmp_path, monkeypatch, error):
    def unavailable(fd):
        raise error

    monkeypatch.setattr(exl3_pool, "_rdma_mount_id", lambda p: 60)
    cache = exl3_cache.Exl3Cache(_tiers(tmp_path)[2:4])
    monkeypatch.setattr(exl3_pool, "_pool_mount_id", unavailable)
    pin = cache.put_tensors(key(), _valid_tensors())
    assert cache.get(key()) == pin and (tmp_path / "nvme0" / key().path).is_file()
    assert not list((tmp_path / "rdma").iterdir())


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ESTALE])
@pytest.mark.parametrize("during", ["scan", "admission"])
def test_unavailable_pool_invalidates_byte_count_and_spills(tmp_path, monkeypatch, code, during):
    def unavailable(_):
        raise OSError(code, "pool unavailable")

    fast, _, slow = _tiers(tmp_path)[-3:]
    if during == "scan":
        scan = exl3_cache._pool_bytes
        monkeypatch.setattr(exl3_cache, "_pool_bytes", lambda fd: unavailable(fd)
                            if os.path.samestat(os.fstat(fd), os.stat(fast.name)) else scan(fd))
    else:
        warm = exl3_cache.Exl3Cache([fast])
        assert warm._reserve(0, 1)
        warm._release(0, 1, False)
        assert warm._budgets[0].used == 0
        fast = fast._replace(admits=unavailable)
    cache = exl3_cache.Exl3Cache([fast, slow])
    pin = cache.put_tensors(key(), _valid_tensors())
    assert cache._budgets[0].used is None and cache._budgets[0].held == 0
    assert (Path(slow.name) / key().path).stat().st_size == pin["size"] and not list(Path(fast.name).glob("*/*"))


def test_pools_charge_entries_and_puts_in_flight(tmp_path):
    probe = exl3_cache.Exl3Cache(tmp_path / "probe")
    size = probe.put_tensors(key(), _valid_tensors(2.5))["size"]
    tiers = [t for t in _tiers(tmp_path / "c", nvme0=size * 3 // 2, nvme1=size * 3 // 2) if not t.rdma]
    cache = exl3_cache.Exl3Cache(tiers)
    for i in range(3):
        cache.put_tensors(key(unit=f"u{i}"), _valid_tensors(2.5))
    counts = {d: len(list((tmp_path / "c" / d).glob("*/*"))) for d in ("nvme0", "nvme1", "nfs")}
    assert counts == {"nvme0": 1, "nvme1": 1, "nfs": 1}
    del cache
    fresh = exl3_cache.Exl3Cache(tiers)
    assert not fresh._reserve(0, size) and not fresh._reserve(1, size) and fresh._reserve(2, size)
    fresh._release(2, size, False)
    empty = exl3_cache.Exl3Cache([t for t in _tiers(tmp_path / "d", nvme0=size * 3 // 2) if t.name.endswith("nvme0")])
    assert empty._reserve(0, size) and not empty._reserve(0, size)  # a put in flight holds its bytes
    empty._release(0, size, False)
    assert empty._reserve(0, size)
    empty._release(0, size, False)


def test_pinned_load_refuses_beyond_host(tmp_path):
    tiers = [Tier("pinned", 1e10, bool), Tier(str(tmp_path), 1e9, bool, host_fits=lambda n: n <= 4096)]
    cache = exl3_cache.Exl3Cache(tiers)
    assert cache.pin
    cache.put_tensors(key(), _valid_tensors(2.5))
    with pytest.raises(MemoryError, match="pinned"):
        cache.load_tensors(key())
    assert cache._pinned == 0


def test_two_readers_share_rounded_pinned_budget(tmp_path, monkeypatch):
    tiers = [Tier("pinned", 1e10, bool), Tier(str(tmp_path), 1e9, bool, host_fits=lambda n: n <= 6144)]
    first, second = exl3_pool.Exl3Reader(tiers), exl3_pool.Exl3Reader(tiers)
    allocate = torch.empty

    def pinned(size, *, dtype, pin_memory):
        assert pin_memory and second._pinned == 4096
        return allocate(size, dtype=dtype)

    monkeypatch.setattr(torch, "empty", pinned)
    _, held = first._host_buffer(3000)
    try:
        with pytest.raises(MemoryError, match="pinned"):
            second._host_buffer(3000)
    finally:
        first._release_pinned(held)
    assert second._pinned == 0
    def refuse(*args, **kwargs):
        raise MemoryError("allocation failed")
    monkeypatch.setattr(torch, "empty", refuse)
    with pytest.raises(MemoryError, match="allocation failed"):
        first._host_buffer(3000)
    assert second._pinned == 0


def test_concurrent_caches_share_initial_scan_and_reservation(tmp_path, monkeypatch):
    a, b, tensors = key(unit="a"), key(unit="b"), _valid_tensors()
    size = len(save(tensors, metadata=exl3_cache.Exl3Cache.metadata(a)))
    fast, _, slow = _tiers(tmp_path, nvme0=size * 3 // 2)[-3:]
    first, second = (exl3_cache.Exl3Cache([fast, slow]) for _ in range(2))
    budget = first._budgets[0]
    assert budget is second._budgets[0]
    scanned, contended = threading.Event(), threading.Event()
    lock, scan = budget.lock, exl3_cache._pool_bytes

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contended.set()
                assert lock.acquire(timeout=60)

        def __exit__(self, *exc):
            lock.release()

    def pause_after_scan(fd):
        used = scan(fd)
        if os.path.samestat(os.fstat(fd), os.stat(fast.name)):
            assert not scanned.is_set() and used == 0 and lock.locked()
            scanned.set()
            assert contended.wait(60)
        return used

    monkeypatch.setattr(budget, "lock", ObservedLock())
    monkeypatch.setattr(exl3_cache, "_pool_bytes", pause_after_scan)
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = workers.submit(first.put_tensors, a, tensors)
        assert scanned.wait(60)
        other = workers.submit(second.put_tensors, b, tensors)
        assert pending.result(60)["size"] == other.result(60)["size"] == size
    assert (Path(fast.name) / a.path).stat().st_size == (Path(slow.name) / b.path).stat().st_size == size
    for cache in (first, second):
        assert [(p.held, p.used) for p in cache._budgets] == [(0, size), (0, size)]


def _competing_writers(tmp_path):
    left, right, slow = _tiers(tmp_path)[-3:]
    blocked = [t._replace(admits=lambda n: False) for t in (left, right)]
    return exl3_cache.Exl3Cache([*blocked, slow]), exl3_cache.Exl3Cache([left, right, slow])


def _on_contention(monkeypatch, *events):
    """Set the events when a writer must wait for the publication lock of another writer."""
    real = fcntl.flock

    def observe(fd, operation):
        if operation == fcntl.LOCK_EX:
            try:
                return real(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                for event in events:
                    event.set()
        return real(fd, operation)

    monkeypatch.setattr(fcntl, "flock", observe)


def test_publication_lock_excludes_other_processes_in_each_pool(tmp_path):
    """A second process cannot take the lock of a path in any pool of a writer that holds it. The lock of another path is free."""
    script = """
import fcntl, sys
from types import SimpleNamespace
from prismaquant import exl3_cache
fcntl.LOCK_EX |= fcntl.LOCK_NB  # refuse at once where a writer would wait
for pool in sys.argv[2:]:
    for path in (sys.argv[1], "other/entry"):
        try:
            with exl3_cache.Exl3Cache(pool)._publication_lock(SimpleNamespace(path=path)):
                print("free")
        except BlockingIOError:
            print("held")
"""
    cache = exl3_cache.Exl3Cache(_tiers(tmp_path))
    pools = [where for where, _, _ in cache.pools]

    def probe():
        return subprocess.run([sys.executable, "-B", "-c", script, key().path, *pools], check=True, capture_output=True, text=True).stdout.split()

    with cache._publication_lock(key()):
        assert probe() == ["held", "free"] * len(pools)
    assert probe() == ["free", "free"] * len(pools)


def test_writers_that_order_shared_pools_differently_do_not_deadlock(tmp_path, monkeypatch):
    """Each writer holds its first pool and finds the other pool busy. It must release its lock before it waits."""
    paths = [tmp_path / name for name in ("a", "b")]
    caches = [exl3_cache.Exl3Cache(paths), exl3_cache.Exl3Cache(paths[::-1])]
    both, real, first = threading.Barrier(2), fcntl.flock, threading.local()

    def meet_after_the_first_lock(fd, operation):
        real(fd, operation)
        if operation == fcntl.LOCK_EX and not hasattr(first, "done"):
            first.done = True
            both.wait(60)

    monkeypatch.setattr(fcntl, "flock", meet_after_the_first_lock)
    with ThreadPoolExecutor(max_workers=2) as workers:
        pins = [workers.submit(c.put_tensors, key(), _valid_tensors()) for c in caches]
        assert pins[0].result(60) == pins[1].result(60)
    assert len(list(tmp_path.glob("*/*/*.safetensors"))) == 1


@pytest.mark.parametrize("conflict", [False, True])
def test_concurrent_puts_serialize_by_path(tmp_path, monkeypatch, conflict):
    slow, fast = _competing_writers(tmp_path)
    k, other = key(), key(source_id="oth") if conflict else key()
    staged, contended = threading.Event(), threading.Event()
    publish = exl3_cache._publish_stream

    def wait_for_racer(*args):
        staged.set()
        assert contended.wait(60)
        return publish(*args)

    monkeypatch.setattr(exl3_cache, "_publish_stream", wait_for_racer)
    _on_contention(monkeypatch, contended)
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = workers.submit(slow.put_tensors, k, _valid_tensors())
        assert staged.wait(60)
        racer = workers.submit(fast.put_tensors, other, _valid_tensors())
        pin = pending.result(60)
        if conflict:
            with pytest.raises(ValueError, match="different EXL3 cache entry"):
                racer.result(60)
            assert fast.get(other) is None
        else:
            assert racer.result(60) == pin
    assert list(tmp_path.glob("*/*/*.safetensors")) == [tmp_path / "nfs" / k.path]
    assert fast.get(k) == slow.get(k) == pin


@pytest.mark.parametrize("slow_first, conflict", [(True, None), (True, "key"), (False, "key"), (True, "planes"), (False, "planes")])
def test_other_process_publishes_between_miss_and_link(tmp_path, monkeypatch, slow_first, conflict):
    slow, fast = _competing_writers(tmp_path)
    first, second = (slow, fast) if slow_first else (fast, slow)
    k, other = key(), key(source_id="oth") if conflict == "key" else key()
    planes = _other_planes(_valid_tensors()) if conflict == "planes" else _valid_tensors()
    missed, linked = threading.Event(), threading.Event()
    settle = second._settle

    def pause_after_miss(k, *args, own=None):
        if own is None:
            assert settle(k, *args) is None
            missed.set()
            assert linked.wait(60)
            return None
        assert (Path(second.pools[own][0]) / k.path).is_file()
        return settle(k, *args, own=own)

    # No lock, as on a file system that does not share its locks between hosts. Both must miss before the first one links.
    monkeypatch.setattr(exl3_cache.Exl3Cache, "_publication_lock", lambda self, k: nullcontext())
    monkeypatch.setattr(second, "_settle", pause_after_miss)
    with ThreadPoolExecutor(max_workers=2) as workers:
        racer = workers.submit(second.put_tensors, other, planes)
        assert missed.wait(60)
        try:
            pin = workers.submit(first.put_tensors, k, _valid_tensors()).result(60)
            original, = tmp_path.glob("*/*/*.safetensors")
            before = original.read_bytes()
        finally:
            linked.set()
        if conflict:
            with pytest.raises(ValueError, match="different EXL3 cache entry" if conflict == "key" else "other planes"):
                racer.result(60)
        else:
            assert racer.result(60) == pin
    remaining, = tmp_path.glob("*/*/*.safetensors")
    if conflict:
        assert remaining == original and remaining.read_bytes() == before
        assert (second.get(other) is None) == (conflict == "key")
    else:
        assert remaining.parent.parent.name in {"nvme0", "nvme1"} and not original.exists()
    assert first.get(k) == second.get(k) == pin


@pytest.mark.parametrize("conflict", [False, True])
@pytest.mark.parametrize("shared_lock", [True, False])
def test_a_link_after_the_check_of_the_other_writer_is_not_accepted_unread(tmp_path, monkeypatch, shared_lock, conflict):
    """Both writers miss. The slow writer links and ends its check. Then the fast writer links planes of the same size and stays in
    its directory sync while the slow writer settles. The slow writer must refuse other planes and accept identical ones.

    The lock excludes this order. Without a shared lock, the scan that removes duplicates compares them first."""
    slow, fast = _competing_writers(tmp_path)
    ours, theirs = _valid_tensors(), _other_planes(_valid_tensors()) if conflict else _valid_tensors()
    missed, checked, linked, settled = (threading.Event() for _ in range(4))
    slow_settle, fast_settle, publish = slow._settle, fast._settle, exl3_cache._publish_stream

    def fast_waits_after_its_miss(*args, own=None):
        pin = fast_settle(*args, own=own)
        if own is None:
            assert pin is None
            missed.set()
            assert checked.wait(60)
        return pin

    def slow_waits_after_its_check(*args, own=None):
        if own is not None:
            checked.set()
            assert linked.wait(60)
        return slow_settle(*args, own=own)

    def fast_stays_in_its_sync(dir_fd, *args):
        made = publish(dir_fd, *args)
        if not os.path.samestat(os.stat("..", dir_fd=dir_fd), os.stat(tmp_path / "nfs")):
            linked.set()
            assert settled.wait(60)
        return made

    monkeypatch.setattr(fast, "_settle", fast_waits_after_its_miss)
    monkeypatch.setattr(slow, "_settle", slow_waits_after_its_check)
    monkeypatch.setattr(exl3_cache, "_publish_stream", fast_stays_in_its_sync)
    if shared_lock:
        _on_contention(monkeypatch, checked, settled)
    else:
        monkeypatch.setattr(exl3_cache.Exl3Cache, "_publication_lock", lambda self, k: nullcontext())
    with ThreadPoolExecutor(max_workers=2) as workers:
        late = workers.submit(fast.put_tensors, key(), theirs)
        assert missed.wait(60)
        early = workers.submit(slow.put_tensors, key(), ours)
        try:
            error = early.exception(60)
        finally:
            checked.set()
            settled.set()
        pin = late.result(60)
    if conflict:
        assert isinstance(error, ValueError) and "other planes" in str(error)
    else:
        assert error is None and early.result() == pin
    remaining, = tmp_path.glob("*/*/*.safetensors")
    assert remaining.parent.parent.name in {"nvme0", "nvme1"}
    assert torch.equal(slow.load_tensors(key())[0]["svh"], theirs["svh"])


def test_reader_refuses_conflict_before_hit(tmp_path):
    fast, slow = tmp_path / "fast", tmp_path / "slow"
    exl3_cache.Exl3Cache(fast).put_tensors(key(source_id="oth"), _valid_tensors())
    reader = exl3_pool.Exl3Reader([fast, slow])
    assert reader.get(key()) is None
    exl3_cache.Exl3Cache(slow).put_tensors(key(), _valid_tensors())
    with pytest.raises(ValueError, match="different EXL3 cache entry"):
        reader.get(key())


def test_cache_streams_the_bytes_save_would_write(tmp_path):
    import json
    cache, k, meta = exl3_cache.Exl3Cache(tmp_path / "pinned"), key(), dict(proxy_error=.25)
    assert cache.pools[0][0].endswith("pinned") and not cache.pin  # a path, never a memory tier
    tensors = _valid_tensors(2.5, bias=True)
    pin = cache.put_tensors(k, tensors, meta=meta)
    ours, theirs = (tmp_path / "pinned" / pin["path"]).read_bytes(), save(tensors, metadata=cache.metadata(k, meta))
    n = int.from_bytes(ours[:8], "little")
    assert len(ours) == len(theirs) and json.loads(ours[8:8 + n]) == json.loads(theirs[8:8 + n])
    assert ours[8 + n:] == theirs[8 + n:]


def test_cache_sink_truncates_a_padded_tail_after_direct_io_fails(tmp_path, monkeypatch):
    data, real, calls = b"x" * 5000, os.pwrite, []
    def pwrite(fd, b, offset):
        calls.append(len(b))
        if len(calls) == 1:
            raise OSError(errno.EINVAL, "direct I/O refused")
        return real(fd, b, offset)
    monkeypatch.setattr(os, "pwrite", pwrite)
    fd = os.open(tmp_path / "f", os.O_WRONLY | os.O_CREAT)
    sink = exl3_cache._Sink(fd, True)
    sink.write(memoryview(data))
    sink.close()
    os.close(fd)
    assert calls[0] == 8192 and not sink.direct and (tmp_path / "f").read_bytes() == data


def test_put_bytes_rejects_truncated_header(tmp_path):
    cache = exl3_cache.Exl3Cache(tmp_path)
    for payload in (b"\0" * 7, (20).to_bytes(8, "little") + b"{}"):
        with pytest.raises(ValueError, match="truncated"):
            cache.put_bytes(key(), payload)
    assert not list(tmp_path.iterdir())


def test_drain_error_closes_slab_and_removes_stage(tmp_path, monkeypatch):
    slabs = []

    def fail(sink, chunk):
        slabs.append(sink.slab)
        raise OSError(errno.EIO, "drain failed")

    cache = exl3_cache.Exl3Cache(tmp_path)
    monkeypatch.setattr(exl3_cache._Sink, "write", fail)
    with pytest.raises(OSError, match="drain failed"):
        cache.put_tensors(key(), _valid_tensors())
    slab, = slabs
    assert slab.closed and not list((tmp_path / key().unit).iterdir())
    assert cache._budgets[0].held == 0


def test_zero_write_refuses_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "pwrite", lambda *args: 0)
    with pytest.raises(OSError, match="short write") as error:
        exl3_cache.Exl3Cache(tmp_path).put_tensors(key(), _valid_tensors())
    assert error.value.errno == errno.EIO and not list((tmp_path / key().unit).iterdir())


def _full_slab_entry():
    return key(rate=4), dict(trellis=torch.full((256, 256, 64), 23, dtype=torch.int16),
                             suh=torch.ones(4096, dtype=torch.half), svh=-torch.ones(4096, dtype=torch.half),
                             mul1=MARKER)


def test_sigkill_after_a_full_slab_write_leaves_no_entry(tmp_path):
    script = """
import os, runpy, sys, time, torch
from prismaquant import exl3_cache

torch.set_num_threads(1)
k, tensors = runpy.run_path(sys.argv[1])["_full_slab_entry"]()
real, written = exl3_cache.os.pwrite, 0
def pwrite(fd, data, offset):
    global written
    count = real(fd, data, offset)
    written += count
    done = offset + count
    if done == exl3_cache._SLAB:
        assert written == done == exl3_cache._SLAB
        os.write(1, b"w")
        time.sleep(600)
    return count
exl3_cache.os.pwrite = pwrite
exl3_cache.Exl3Cache(sys.argv[2]).put_tensors(k, tensors)
"""
    with subprocess.Popen([sys.executable, "-B", "-c", script, __file__, str(tmp_path)], stdout=subprocess.PIPE) as child:
        try:
            assert select.select([child.stdout], [], [], 60)[0] and child.stdout.read(1) == b"w"
            os.kill(child.pid, signal.SIGKILL)
            assert child.wait(timeout=60) == -signal.SIGKILL
        finally:
            if child.poll() is None:
                child.kill()
    cache = exl3_cache.Exl3Cache(tmp_path)
    k, tensors = _full_slab_entry()
    assert cache.get(k) is None
    stage, = (tmp_path / k.unit).iterdir()
    assert stage.suffix == ".tmp" and stage.stat().st_size == exl3_cache._SLAB
    pin = cache.put_tensors(k, tensors)
    assert pin["size"] > exl3_cache._SLAB and cache.get(k) == pin
    loaded, _ = cache.load_tensors(k)
    assert loaded.keys() == tensors.keys() and all(torch.equal(loaded[n], t) for n, t in tensors.items())
