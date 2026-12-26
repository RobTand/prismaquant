"""Check Rust I/O against known bytes, digests, records and errors."""
from __future__ import annotations

import errno
import hashlib
import json
import mmap
import os
from pathlib import Path
import signal
import threading

import pytest

from prismaquant import io_rs, rust_engines
from prismaquant.io_buffers import SealedBuffer, copy_extent
from prismaquant.io_engine import read_file
from prismaquant.pact_campaign_package import _stable_shard

GOOD_PIN = "0" * 64


def _data(n: int, seed: int = 7) -> bytes:
    return bytes((i * 131 + seed) % 251 for i in range(n))


@pytest.mark.parametrize("env, match", [
    ({io_rs.SHA_ENV: GOOD_PIN}, "set without"),
    ({io_rs.LIB_ENV: "/x.so"}, "SHA-256"),
    ({io_rs.LIB_ENV: "/x.so", io_rs.SHA_ENV: "A" * 64}, "SHA-256"),
    ({io_rs.LIB_ENV: "lib.so", io_rs.SHA_ENV: GOOD_PIN}, "absolute path"),
    ({io_rs.LIB_ENV: "/a/../x.so", io_rs.SHA_ENV: GOOD_PIN}, "absolute path"),
    ({io_rs.LIB_ENV: "/nonexistent/x.so", io_rs.SHA_ENV: GOOD_PIN}, "cannot open"),
])
def test_bad_configuration_raises_and_never_falls_back(monkeypatch, env, match):
    for name in (io_rs.LIB_ENV, io_rs.SHA_ENV):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises((io_rs.IoRsError, rust_engines.RustEnvError), match=match):
        copy_extent(0, 1, 0, 0)


def test_symlinks_fifos_and_wrong_bytes_are_refused(monkeypatch, tmp_path):
    real = tmp_path / "lib.so"
    real.write_bytes(b"\x7fELF not a library")
    (tmp_path / "link.so").symlink_to(real)
    (tmp_path / "dir").symlink_to(tmp_path, target_is_directory=True)
    os.mkfifo(tmp_path / "fifo.so")
    monkeypatch.setenv(io_rs.SHA_ENV, hashlib.sha256(real.read_bytes()).hexdigest())
    for name, match in [("link.so", "cannot open"), ("dir/lib.so", "cannot open"),
                        ("fifo.so", "not a regular file"), ("lib.so", "cannot load")]:
        monkeypatch.setenv(io_rs.LIB_ENV, str(tmp_path / name))
        with pytest.raises(io_rs.IoRsError, match=match):
            io_rs.library()
    monkeypatch.setenv(io_rs.SHA_ENV, GOOD_PIN)
    monkeypatch.setenv(io_rs.LIB_ENV, str(real))
    with pytest.raises(io_rs.IoRsError, match="mismatch"):
        io_rs.library()


@pytest.mark.parametrize("size", [0, 1, 4095, (8 << 20) + 17])
def test_sealed_read_parity(tmp_path, size):
    path = tmp_path / "f.bin"
    path.write_bytes(_data(size))
    raw, receipt, signature = read_file(path, size, sealed=True)
    try:
        assert receipt["sha256"] == hashlib.sha256(_data(size)).hexdigest() and bytes(raw) == _data(size)
        raw.require_sealed()
    finally:
        raw.close()
    with pytest.raises(RuntimeError, match="exceeds"):
        read_file(path, size - 1, sealed=True)
    with open(path, "rb") as handle:
        for declared, offset, eof in [(size + 1, 0, True), (max(size - 1, 1), 0, True), (max(size, 1), 1, False)]:
            buffer = SealedBuffer(declared)
            try:
                exact = buffer.fill(handle.fileno(), source_offset=offset, require_eof=eof)
                assert exact == (offset + declared <= size and (not eof or offset + declared == size))
            finally:
                buffer.close()


def test_copy_extent_parity(tmp_path):
    source = tmp_path / "s"
    source.write_bytes(_data(3 << 20))
    with open(source, "rb") as src, open(tmp_path / "d", "wb") as dst:
        digest = copy_extent(src.fileno(), dst.fileno(), 5, (2 << 20) + 3, chunk_bytes=1 << 20)
        with pytest.raises(RuntimeError, match="truncated"):
            copy_extent(src.fileno(), dst.fileno(), (3 << 20) - 4, 8)
    assert digest == hashlib.sha256(_data(3 << 20)[5:(2 << 20) + 8]).hexdigest()
    assert (tmp_path / "d").read_bytes()[:(2 << 20) + 3] == _data(3 << 20)[5:(2 << 20) + 8]


def _shard_parts(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(_data(5000, 1))
    b.write_bytes(_data(9000, 2))
    return {"w.z": ({"dtype": "BF16", "shape": [10, 100]}, (str(b), 1000, 3000)),
            "w.a": ({"dtype": "U8", "shape": [7]}, (str(a), 3, 10)),
            "w.e": ({"dtype": "F32", "shape": [0]}, (str(a), 0, 0))}


def test_stable_shard_parity_and_strict_header(tmp_path, monkeypatch):
    parts = _shard_parts(tmp_path)
    out = tmp_path / "out.safetensors"
    payload, record = _stable_shard(out, parts)
    raw = out.read_bytes()
    assert record == dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)) and payload == 2007
    length = int.from_bytes(raw[:8], "little")
    assert json.loads(raw[8:8 + length])["w.a"]["data_offsets"] == [0, 7]
    assert raw[8 + length:] == _data(5000, 1)[3:10] + _data(9000, 2)[1000:3000]
    with open(out, "rb") as handle:
        assert io_rs.check_safetensors_header(handle.fileno()) == (8 + length, 3)
    with pytest.raises(FileExistsError):
        _stable_shard(out, parts)
    parts["w.z"] = (parts["w.z"][0], (str(tmp_path / "b.bin"), 8000, 10000))
    with pytest.raises(ValueError, match="short tensor read"):
        _stable_shard(tmp_path / "short.safetensors", parts)


@pytest.mark.parametrize("body, payload, match", [
    (b"[]", 0, "not an object"), (b'{"a":', 0, "not JSON"),
    (b'{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,1]}}', 1, "byte size"),
    (b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}',
     2, "tile"),
    (b'{"a":{"dtype":"X","shape":[],"data_offsets":[0,0]}}', 0, "dtype"),
])
def test_strict_header_refusals(tmp_path, body, payload, match):
    path = tmp_path / "h.safetensors"
    path.write_bytes(len(body).to_bytes(8, "little") + body + bytes(payload))
    with open(path, "rb") as handle, pytest.raises(ValueError, match=match):
        io_rs.check_safetensors_header(handle.fileno())
    path.write_bytes((1 << 40).to_bytes(8, "little"))
    with open(path, "rb") as handle, pytest.raises(ValueError, match="length out of range"):
        io_rs.check_safetensors_header(handle.fileno())


def test_pread_batch_requires_abi_two(monkeypatch):
    assert io_rs.ABI_VERSION == io_rs.library().pqio_abi_version() == 2
    monkeypatch.setattr(io_rs, "_cache", {})
    monkeypatch.setattr(io_rs, "ABI_VERSION", 1)
    with pytest.raises(io_rs.IoRsError, match="ABI version differs"):
        io_rs.pread_batch([], [])


@pytest.mark.parametrize("workers", [0, 1, 3])
def test_pread_batch_disjoint_ranges_and_empty_destinations(tmp_path, workers):
    # At most three readers and 1 MiB of data per worker.
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"abcdefgh")
    b.write_bytes(b"01234567")
    with a.open("rb") as first, b.open("rb") as second:
        x, y = first.fileno(), second.fileno()
        buffers = [bytearray(b"......"), bytearray(b"....."), bytearray()]
        spans = [(x, 4, 1, 1, 3), (y, 2, 0, 3, 3), (x, 1, 0, 0, 3), (y, 99, 2, 0, 0)]
        before = io_rs.calls["pread_batch"]
        io_rs.pread_batch(buffers, iter(spans), workers=workers)
        assert io_rs.calls["pread_batch"] == before + 1
        assert buffers == [b"bcd234", b".efg.", b""]
        assert first.tell() == second.tell() == 0
        buffers[0].extend(b"!")  # the export ended


@pytest.mark.parametrize("flag", [True, False])
def test_pread_rejects_boolean_fields(flag):
    with pytest.raises(TypeError, match="bool"):
        io_rs.pread_batch([], [], workers=flag)
    for i in range(5):
        span = [0, 0, 0, 0, 0]
        span[i] = flag
        with pytest.raises(TypeError, match="bool"):
            io_rs.pread_batch([bytearray(1)], [span])
    for args in [((flag, 0), range(1), 0), ((0, flag), range(1), 0),
                 ((0, 0), range(1), flag), ((0, 0), flag, 0)]:
        with pytest.raises(TypeError):
            io_rs.pread_span(*args)


def test_pread_accepts_index_protocol(tmp_path):
    class Index:
        def __init__(self, value):
            self.value = value

        def __index__(self):
            return self.value

    path = tmp_path / "source"
    path.write_bytes(b"abcd")
    buf = bytearray(b"....")
    with path.open("rb") as f:
        span = (f.fileno(), 2, 0, 1, 2)
        assert io_rs.pread_span((Index(f.fileno()), Index(0)), range(1, 3), Index(2)) == span
        io_rs.pread_batch([buf], [map(Index, span)], workers=Index(1))
    assert buf == b".cd."


def test_pread_batch_large_permutation(tmp_path):
    # Four readers and less than 32 MiB of batch data, including native arrays.
    n = 200_000
    path = tmp_path / "many"
    data = _data(n)
    path.write_bytes(data)
    out = bytearray(n)
    with path.open("rb") as file:
        fd = file.fileno()
        spans = ((fd, i, 0, (i % 2) * (n // 2) + i // 2, 1) for i in range(n))
        io_rs.pread_batch([out], spans, workers=4)
    assert out == data[::2] + data[1::2]


def test_pread_batch_rejects_bad_spans_and_releases_exports(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"abc")
    buf = bytearray(b"....")
    with path.open("rb") as f, (tmp_path / "out").open("wb") as out:
        fd = f.fileno()
        with pytest.raises(io_rs.IoRsError, match="status 4"):
            io_rs.pread_batch([buf, memoryview(buf)[1:]], [(fd, 0, 1, 0, 2), (fd, 1, 0, 0, 2)])
        with pytest.raises(io_rs.IoRsError, match="status 4"):
            io_rs.pread_batch([buf], [(fd, 2**64 - 1, 0, 0, 1)])
        for span in [(-1, 0, 0, 0, 1), (2**32 + fd, 0, 0, 0, 1), (fd, -1, 0, 0, 1),
                     (fd, 0, -1, 0, 1), (fd, 0, 0, -1, 1), (fd, 0, 0, 2, 3), (fd, 0, 0, 0, -1)]:
            with pytest.raises(ValueError):
                io_rs.pread_batch([buf], [span])
        assert buf == b"...."
        errors = [(fd, 2, 0, 0, 2), (out.fileno(), 0, 0, 2, 1)]
        with pytest.raises(EOFError, match="span 0 truncated"):
            io_rs.pread_batch([buf], errors, workers=2)
        with pytest.raises(OSError, match="span 0") as failure:
            io_rs.pread_batch([buf], reversed(errors), workers=2)
        assert failure.value.errno == errno.EBADF
        buf.extend(b"!")


def test_pread_batch_after_parent_used_workers(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"ab")
    with path.open("rb") as f:
        spans = [(f.fileno(), i, 0, 1 - i, 1) for i in range(2)]
        io_rs.pread_batch([bytearray(2)], spans, workers=2)
        pid = os.fork()
        if not pid:
            signal.alarm(30)
            try:
                buf = bytearray(2)
                io_rs.pread_batch([buf], spans, workers=2)
                os._exit(int(buf != b"ba"))
            finally:
                os._exit(2)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0


def test_hash_files_matches_hashlib_and_reports_each_failure(tmp_path):
    paths = []
    for i in range(12):
        paths.append(tmp_path / f"f{i}")
        paths[-1].write_bytes(_data(i * 70_001, i))
    handles = [open(p, "rb") for p in paths]
    try:
        files = [(h.fileno(), os.fstat(h.fileno()).st_size) for h in handles]
        files[4] = (files[4][0], files[4][1] + 1)
        files[5] = (directory := os.open(tmp_path, os.O_RDONLY), 0)
        out = io_rs.hash_files(files, workers=3)
    finally:
        for h in handles:
            h.close()
        os.close(directory)
    for i, (path, got) in enumerate(zip(paths, out)):
        if i == 4:
            assert isinstance(got, RuntimeError)
        elif i == 5:
            assert isinstance(got, OSError) and got.errno == 21
        else:
            assert got == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("where", ["tmp", "shm"])
@pytest.mark.parametrize("unaligned", [False, True])
def test_spill_ring_round_trip_and_fallback(tmp_path, where, unaligned):
    root = tmp_path if where == "tmp" else Path("/dev/shm")
    fd = os.open(root, os.O_RDWR | os.O_TMPFILE, 0o600)
    size = 3 * 4096 + (7 if unaligned else 0)
    slabs = [mmap.mmap(-1, size) for _ in range(6)]  # page-aligned, so O_DIRECT can take them
    for i, slab in enumerate(slabs):
        slab[:] = _data(size, i)
    try:
        with io_rs.SpillRing(fd, workers=3, depth=2) as ring:
            tickets = [ring.write(slab, i * 16384) for i, slab in enumerate(slabs)]
            for ticket in tickets:
                ring.wait(ticket)
            back = [mmap.mmap(-1, size) for _ in slabs]
            for ticket in [ring.read_into(buf, i * 16384) for i, buf in enumerate(back)]:
                ring.wait(ticket)
            assert [bytes(b) for b in back] == [bytes(s) for s in slabs]
            counters = ring.counters
            with pytest.raises((RuntimeError, io_rs.IoRsError)):
                ring.wait(tickets[0])
    finally:
        os.close(fd)
    assert counters["bytes_written"] == counters["bytes_read"] == 6 * size
    assert counters["direct_ops"] + counters["buffered_ops"] == 12
    if unaligned:
        assert counters["direct_ops"] == 0 and counters["direct_fallbacks"] == 1
    else:  # direct on every op, or a file system that refused the flag once
        assert (counters["direct_ops"], counters["direct_fallbacks"]) in ((12, 0), (0, 1)), counters
        print(f"spill {where}: {counters}")


def test_spill_ring_close_drains_before_the_first_error(tmp_path):
    path = tmp_path / "ro"
    path.write_bytes(b"")
    fd = os.open(path, os.O_RDONLY)
    try:
        ring = io_rs.SpillRing(fd, workers=2, depth=1)
        for i in range(5):
            ring.write(bytearray(4096), i * 4096)
        with pytest.raises(OSError) as raised:
            ring.close()
        assert raised.value.errno == 9
        ring.close()  # closed once; a second close does nothing
    finally:
        os.close(fd)


def test_spill_ring_concurrent_submitters(tmp_path):
    fd = os.open(tmp_path, os.O_RDWR | os.O_TMPFILE, 0o600)
    errors = []
    try:
        with io_rs.SpillRing(fd, workers=4, depth=4) as ring:
            def submit(k):
                try:
                    for j in range(8):
                        ring.wait(ring.write(bytes([k]) * 8192, (k * 8 + j) * 8192))
                except BaseException as exc:  # noqa: BLE001 -- asserted below
                    errors.append(exc)
            threads = [threading.Thread(target=submit, args=(k,)) for k in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        data = os.pread(fd, 6 * 8 * 8192, 0)
    finally:
        os.close(fd)
    assert not errors and all(data[i * 8192] == i // 8 for i in range(48))


def test_failed_refill_leaves_no_digest(tmp_path):
    (tmp_path / "full").write_bytes(_data(8192))
    (tmp_path / "short").write_bytes(_data(8191, 3))
    buffer = SealedBuffer(8192)
    try:
        with open(tmp_path / "full", "rb") as full, open(tmp_path / "short", "rb") as short:
            assert buffer.fill(full.fileno())
            assert not buffer.fill(short.fileno())
        assert buffer._digest is None
        assert buffer.seal() == hashlib.sha256(_data(8191, 3) + _data(8192)[8191:]).hexdigest()
    finally:
        buffer.close()


def test_stable_shard_opens_each_source_once(tmp_path, monkeypatch):
    source = tmp_path / "s.bin"
    source.write_bytes(_data(4096))
    parts = {f"t{i}": ({"dtype": "U8", "shape": [100]}, (str(source), i * 100, i * 100 + 100)) for i in range(20)}
    opened, real_open = [], open

    def counting(path, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", counting)
    _stable_shard(tmp_path / "out.safetensors", parts)
    assert opened.count(str(source)) == 1


def test_close_waits_for_native_calls_and_refuses_later_ones(tmp_path):
    fd = os.open(tmp_path, os.O_RDWR | os.O_TMPFILE, 0o600)
    ring = io_rs.SpillRing(fd, workers=2, depth=2)
    outcomes, start = [], threading.Barrier(5)

    def hammer():
        start.wait()
        try:
            while True:
                ring.wait(ring.write(bytes(4096), 0))
                ring.counters
        except io_rs.IoRsError as exc:
            outcomes.append(str(exc))
        except BaseException as exc:  # noqa: BLE001 -- asserted below
            outcomes.append(repr(exc))

    threads = [threading.Thread(target=hammer) for _ in range(4)]
    try:
        for t in threads:
            t.start()
        start.wait()
        ring.close()
        for t in threads:
            t.join(30)
    finally:
        os.close(fd)
    assert outcomes == ["spill ring is closed"] * 4, outcomes
    with pytest.raises(io_rs.IoRsError, match="closed"):
        ring.counters


def test_a_forked_child_cannot_use_an_inherited_ring(tmp_path):
    fd = os.open(tmp_path, os.O_RDWR | os.O_TMPFILE, 0o600)
    try:
        with io_rs.SpillRing(fd) as ring:
            pid = os.fork()
            if pid == 0:
                try:
                    ring.counters
                    os._exit(1)
                except io_rs.IoRsError:
                    os._exit(0 if io_rs.library() is not None else 2)
            _, status = os.waitpid(pid, 0)
            assert os.waitstatus_to_exitcode(status) == 0
    finally:
        os.close(fd)


def test_a_refused_wait_keeps_the_buffer_export_until_close(tmp_path):
    fd = os.open(tmp_path, os.O_RDWR | os.O_TMPFILE, 0o600)
    try:
        ring = io_rs.SpillRing(fd, workers=1, depth=1)
        ticket = ring.write(bytearray(4096), 0)
        ring._closing = True  # close() has started: the wait is refused before it runs
        with pytest.raises(io_rs.IoRsError, match="closed"):
            ring.wait(ticket)
        assert ticket in ring._owners
        ring._closing = False
        ring.close()
        assert not ring._owners
    finally:
        os.close(fd)


def test_a_forked_child_is_refused_before_it_takes_the_gate(tmp_path):
    fd = os.open(tmp_path, os.O_RDWR | os.O_TMPFILE, 0o600)
    try:
        with io_rs.SpillRing(fd) as ring:
            with ring._gate:  # the child inherits the gate locked
                pid = os.fork()
                if pid == 0:
                    signal.alarm(10)  # a deadlock ends the child with SIGALRM, not a pass
                    codes = []
                    for call in (lambda: ring.counters, lambda: ring.write(bytes(8), 0),
                                 lambda: ring.wait(0), ring.close):
                        try:
                            call()
                            codes.append(1)
                        except io_rs.IoRsError:
                            codes.append(0)
                    os._exit(max(codes))
            _, status = os.waitpid(pid, 0)
            assert os.waitstatus_to_exitcode(status) == 0
    finally:
        os.close(fd)


def test_an_interrupted_close_can_be_retried_and_frees_the_ring(tmp_path, monkeypatch):
    fd = os.open(tmp_path, os.O_RDWR | os.O_TMPFILE, 0o600)
    try:
        ring = io_rs.SpillRing(fd, workers=1, depth=1)
        ring.wait(ring.write(bytearray(4096), 0))
        ring._inflight = 1  # a native call on another thread

        def interrupted(*_):
            raise KeyboardInterrupt

        monkeypatch.setattr(ring._gate, "wait", interrupted)
        with pytest.raises(KeyboardInterrupt):
            ring.close()
        assert ring._closing and ring._handle is not None
        with pytest.raises(io_rs.IoRsError, match="closed"):
            ring.counters
        ring._inflight = 0
        monkeypatch.undo()
        ring.close()
        assert ring._handle is None
        ring.close()  # closed once; a second close does nothing
    finally:
        os.close(fd)
