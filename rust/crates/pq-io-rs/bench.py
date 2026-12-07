"""Throughput of pq-io-rs against the Python references (run in Flux, never on a fleet host).

usage: python bench.py SCRATCH_DIR [GiB]

Each case runs the Python reference and the Rust engine on the same files,
alternating which goes first over 3 rounds, and prints the median wall time,
GB/s and CPU seconds (user+sys, all threads) as one JSON line per case. The
working set is read once before timing, so the hash cases measure hashing.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
from pathlib import Path
import statistics
import sys
import time

from prismaquant import io_rs
from prismaquant.digests import file_sha256hex
from prismaquant.io_engine import read_file
from prismaquant.pact_campaign_package import _stable_shard

SCRATCH, GIB = Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
WORKERS = len(os.sched_getaffinity(0))
RUST = io_rs.library
assert RUST() is not None, "no pq-io-rs library: set PQ_IO_RS and PQ_IO_RS_SHA256, or run where PINS resolves"


def engine(name):
    io_rs.library = RUST if name == "rust" else (lambda: None)


def timed(fn):
    t0, c0 = time.perf_counter(), os.times()
    result = fn()
    c1 = os.times()
    return time.perf_counter() - t0, (c1.user - c0.user) + (c1.system - c0.system), result


def case(name, nbytes, arms, check=None):
    rows = {arm: [] for arm in arms}
    results = {}
    for round_ in range(3):
        for arm in (list(arms) if round_ % 2 == 0 else list(arms)[::-1]):
            setup, fn = arms[arm]
            engine(setup)
            wall, cpu, results[arm] = timed(fn)
            rows[arm].append((wall, cpu))
    if check is not None:
        check(results)
    out = {"case": name, "bytes": nbytes, "workers": WORKERS}
    for arm, samples in rows.items():
        wall = statistics.median(w for w, _ in samples)
        out[arm] = {"wall_s": round(wall, 4), "GBps": round(nbytes / wall / 1e9, 3),
                    "cpu_s": round(statistics.median(c for _, c in samples), 3)}
    print(json.dumps(out), flush=True)


def same(results):
    values = list(results.values())
    assert all(v == values[0] for v in values), results


def main():
    files = []
    per = int(GIB * (1 << 30)) // 8
    block = os.urandom(1 << 20)
    for i in range(8):
        path = SCRATCH / f"src{i}.bin"
        with open(path, "wb") as out:
            for _ in range(per >> 20):
                out.write(block)
        files.append(path)
    total = sum(p.stat().st_size for p in files)
    for p in files:
        file_sha256hex(p)  # warm the page cache

    one = files[0]
    with open(one, "rb") as h:
        fd, size = h.fileno(), os.fstat(h.fileno()).st_size
        case("hash 1 file, 1 core", size, {
            "python_hashlib": ("python", lambda: file_sha256hex(one)),
            "rust_openssl": ("rust", lambda: io_rs.read_hash_into(fd, 0, 0, size, True)),
        }, same)

    def python_pool():
        with ThreadPoolExecutor(WORKERS) as pool:
            return list(pool.map(file_sha256hex, files))

    def rust_many():
        handles = [open(p, "rb") for p in files]
        try:
            return io_rs.hash_files([(h.fileno(), os.fstat(h.fileno()).st_size) for h in handles], WORKERS)
        finally:
            for h in handles:
                h.close()

    case(f"hash {len(files)} files", total, {
        "python_serial": ("python", lambda: [file_sha256hex(p) for p in files]),
        "python_threadpool": ("python", python_pool),
        "rust_rayon": ("rust", rust_many),
    }, same)

    def sealed():
        raw, receipt, _ = read_file(one, size, sealed=True)
        raw.close()
        return receipt["sha256"]

    case("sealed read_file", size, {"python": ("python", sealed), "rust": ("rust", sealed)}, same)

    span = min((1 << 30) // 4, per - 4096)  # four spans, each inside one source file
    parts = {f"t{i}": ({"dtype": "U8", "shape": [span]}, (str(files[i]), 4096, 4096 + span)) for i in range(4)}
    counter = iter(range(10**6))

    def shard(old=False):
        path = SCRATCH / f"shard{next(counter)}.safetensors"
        try:
            _, record = _stable_shard(path, parts)
            if old:  # the code before this change hashed the shard on a second read
                record = dict(sha256=file_sha256hex(path), bytes=path.stat().st_size)
            return record
        finally:
            path.unlink()

    case(f"stable shard {4 * span >> 20} MiB", 4 * span, {
        "python_write_then_rehash (old)": ("python", lambda: shard(True)),
        "python_fused": ("python", shard),
        "rust_fused": ("rust", shard),
    }, same)

    slab_bytes, slabs = 64 << 20, 16
    sources = [mmap.mmap(-1, slab_bytes) for _ in range(4)]
    for m in sources:
        m[:] = os.urandom(slab_bytes)
    for where in (SCRATCH, Path("/dev/shm")):
        def spill(workers):
            fd = os.open(where, os.O_RDWR | os.O_TMPFILE, 0o600)
            try:
                with io_rs.SpillRing(fd, workers=workers, depth=4) as ring:
                    for t in [ring.write(sources[i % 4], i * slab_bytes) for i in range(slabs)]:
                        ring.wait(t)
                    back = [mmap.mmap(-1, slab_bytes) for _ in range(4)]
                    for first in range(0, slabs, 4):
                        for t in [ring.read_into(back[j], (first + j) * slab_bytes) for j in range(4)]:
                            ring.wait(t)
                    return ring.counters["bytes_read"]
            finally:
                os.close(fd)

        case(f"spill write+read {where}", 2 * slabs * slab_bytes, {
            "python_sync": ("python", lambda: spill(1)),
            "rust_ring_4": ("rust", lambda: spill(4)),
        }, same)
    print(json.dumps({"calls": dict(io_rs.calls)}))


if __name__ == "__main__":
    main()
