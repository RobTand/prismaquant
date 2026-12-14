"""The Rust fused-group fold matches the Python reference row for row (PQ #5644).

The differential test runs the engine that ``rust_engines.locate_engine`` finds;
the bridge tests pin a stub script.
"""
from __future__ import annotations

import errno
import json
import marshal
import math
import os
import random
import struct
import sys

import pytest

from prismaquant import allocator_candidates as ac
from prismaquant.digests import bytes_sha256hex

ENV, PIN = "PQ_ALLOC_CANDIDATES_RS", "PQ_ALLOC_CANDIDATES_RS_SHA256"
MENUS = [[(1, 0.5, "a"), (2, 0.25, "b")], [(3, 1.0, "c")]]
ROW = struct.pack("=qdII", 5, 1.25, 1, 0)


def _stub(tmp_path, monkeypatch, reply=b"", code=0):
    """Pin a script that checks the request, then answers ``reply`` and exits ``code``."""
    tmp_path = tmp_path.resolve()
    (tmp_path / "reply").write_bytes(reply)
    program = tmp_path / "stub"
    program.write_text(f"#!{sys.executable}\nimport json, sys\n"
                       "assert json.load(sys.stdin)['schema'] == 'prismaquant.alloc_candidates.fold.request.v1'\n"
                       f"sys.stdout.buffer.write(open({str(tmp_path / 'reply')!r}, 'rb').read())\n"
                       f"sys.stderr.write('bad request'); sys.exit({code})\n")
    program.chmod(0o755)
    monkeypatch.setenv(ENV, str(program))
    monkeypatch.setenv(PIN, bytes_sha256hex(program.read_bytes()))


def _reply(body=b"", **fields):
    header = {"schema": "prismaquant.alloc_candidates.fold.result.v1", "sizes": [2], "refused": None,
              "declined": None, "rows": 0, "members": 2, **fields}
    return json.dumps(header).encode() + b"\n" + body


def _fold(menus=MENUS):
    return ac._legacy_fused_frontier(menus, True, "g")


def test_bridge_maps_picks_and_raises_a_consistent_guard(tmp_path, monkeypatch):
    _stub(tmp_path, monkeypatch, _reply(ROW, rows=1, sizes=[2, 1]))
    assert _fold() == ([(5, 1.25, ("b", "c"))], [2, 1])
    monkeypatch.setattr(ac, "_GROUP_FOLD_MAX_PAIRS", 1)
    _stub(tmp_path, monkeypatch, _reply(refused=[2, 1]))
    with pytest.raises(AssertionError, match=r"would build 2 intermediate options \(2 x 1\)"):
        _fold()


@pytest.mark.parametrize("reply, code, match", [
    (_reply(), 2, "exited 2: bad request"),
    (_reply(schema="other"), 0, "header"),
    (_reply(extra=1), 0, "header"),
    (_reply()[:-1], 0, "no header line"),
    (b'{"schema": 1, "schema": 2}\n', 0, "duplicate"),
    (b'{"schema": NaN}\n', 0, "constant"),
    (_reply(ROW[:-4], rows=1, sizes=[2, 1]), 0, "body bytes"),
    (_reply(ROW, rows=True, sizes=[2, 1]), 0, "counts"),
    (_reply(members=True), 0, "counts"),
    (_reply(sizes=[True]), 0, "counts"),
    (_reply(sizes=[3]), 0, "follow"),
    (_reply(refused=[1, 1], sizes=[1]), 0, "follow"),
    (_reply(refused=[True, 1]), 0, "refusal"),
    (_reply(declined=1), 0, "decline"),
    (_reply(declined=""), 0, "decline"),
    (_reply(declined="d", sizes=[2, 1]), 0, "stop reply"),
    (_reply(b"x", declined="d"), 0, "trailing"),
    (_reply(b"x", refused=[2, 1]), 0, "trailing"),
    (_reply().decode().encode("utf-16"), 0, "UTF-8"),
    (_reply().decode().encode("utf-32"), 0, "UTF-8"),
    (b'{"schema": "\xff"}\n', 0, "UTF-8"),
    (b'{"schema": "\\ud800"}\n', 0, "surrogate"),
    (_reply(struct.pack("=qdII", 5, math.nan, 1, 0), rows=1, sizes=[2, 1]), 0, "non-finite"),
    (_reply(struct.pack("=qdII", 5, -math.inf, 1, 0), rows=1, sizes=[2, 1]), 0, "non-finite"),
    (_reply(struct.pack("=qdII", 5, 1.25, 2, 0), rows=1, sizes=[2, 1]), 0, "outside its menu"),
])
def test_malformed_replies_fail_closed(tmp_path, monkeypatch, reply, code, match):
    _stub(tmp_path, monkeypatch, reply, code)
    with pytest.raises(ValueError, match=match):
        _fold()


def test_refusal_must_match_the_reduced_menus(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "_GROUP_FOLD_MAX_PAIRS", 1)
    _stub(tmp_path, monkeypatch, _reply(refused=[2, 2]))  # member 1's two rows reduce to one
    with pytest.raises(ValueError, match="refusal"):
        _fold([MENUS[0], [(3, 1.0, "c"), (4, 2.0, "d")]])


def test_configuration_fails_closed_before_the_input(tmp_path, monkeypatch):
    _stub(tmp_path, monkeypatch, _reply(ROW, rows=1, sizes=[2, 1]))
    path, pin = os.environ[ENV], os.environ[PIN]
    tmp_path = tmp_path.resolve()
    (tmp_path / "link").symlink_to(path)
    (tmp_path / "dir").symlink_to(tmp_path)
    os.mkfifo(tmp_path / "fifo")
    for env, match in [({PIN: None}, PIN), ({ENV: None}, ENV), ({ENV: ""}, ENV), ({ENV: f" {path}"}, ENV),
                       ({ENV: "stub"}, ENV), ({PIN: ""}, PIN), ({PIN: f"{pin} "}, PIN), ({PIN: pin.upper()}, PIN),
                       ({PIN: "0" * 64}, "does not hash"), ({ENV: str(tmp_path / "link")}, "symbolic"),
                       ({ENV: str(tmp_path / "fifo")}, "regular file"), ({ENV: "/" + path}, ENV),
                       ({ENV: f"{tmp_path}/./stub"}, ENV), ({ENV: str(tmp_path / "dir" / "stub")}, "symbolic|directory")]:
        with monkeypatch.context() as patch:
            for key, value in env.items():
                patch.delenv(key) if value is None else patch.setenv(key, value)
            with pytest.raises((ValueError, OSError), match=match):
                _fold([[(1 << 64, 0.5, "a")]])


def _interrupt_close(monkeypatch, interrupt):
    """Record ``os.open``/``os.close``; a close ``interrupt`` selects closes, then raises KeyboardInterrupt."""
    opened, closed, real_open, real_close = [], [], os.open, os.close

    def record_open(path, *args, **kwargs):
        opened.append((real_open(path, *args, **kwargs), os.fspath(path)))
        return opened[-1][0]

    def interrupt_close(fd):
        closed.append(fd)
        real_close(fd)
        if interrupt(fd, opened):
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(os, "close", interrupt_close)
    return opened, closed


def _each_released_once(opened, closed):
    for fd, _ in opened:
        with pytest.raises(OSError) as closed_fd:
            os.fstat(fd)
        assert closed_fd.value.errno == errno.EBADF
    assert sorted(closed) == sorted(fd for fd, _ in opened)


def test_an_interrupted_directory_close_leaks_no_descriptor(tmp_path, monkeypatch):
    _stub(tmp_path, monkeypatch, _reply(ROW, rows=1, sizes=[2, 1]))
    opened, closed = _interrupt_close(monkeypatch, lambda fd, opened: opened[-1][1] == "stub" and fd == opened[-2][0])
    with pytest.raises(KeyboardInterrupt):
        _fold()
    _each_released_once(opened, closed)


def test_an_interrupted_parent_close_leaks_no_descriptor(tmp_path, monkeypatch):
    from prismaquant.io_buffers import open_nofollow_directory
    opened, closed = _interrupt_close(monkeypatch, lambda fd, opened: fd == opened[0][0])
    with pytest.raises(KeyboardInterrupt):
        open_nofollow_directory(str(tmp_path.resolve()))
    _each_released_once(opened, closed)


def _reference(menus, pareto, label):
    def reduce(rows):
        if not pareto:
            return sorted(rows)
        best, result = math.inf, []
        for row in sorted(rows, key=lambda r: r[:2]):
            if row[1] < best:
                best = row[1]
                result.append(row)
        return result

    rows, sizes = reduce([(b, c, (f,)) for b, c, f in menus[0]]), []
    sizes.append(len(rows))
    for menu in menus[1:]:
        options = reduce(menu)
        if len(rows) * len(options) > ac._GROUP_FOLD_MAX_PAIRS:
            raise ac._fold_guard_error(label, len(rows), len(options))
        rows = reduce([(a + b, x + y, fs + (f,)) for a, x, fs in rows for b, y, f in options])
        sizes.append(len(rows))
    return rows, sizes


def _outcome(menus, pareto=True, fold=ac._legacy_fused_frontier):
    try:
        result = fold(menus, pareto, "group")
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return marshal.dumps(result, 2)  # version 2: no object references, floats as 8 IEEE bytes


@pytest.mark.parametrize("menus", [[[(2, 0.25, "b")], member] for member in (
    [(1 << 63, 0.5, "a")], [(-(1 << 63) - 1, 0.5, "a")], [(10 ** 400, 0.5, "a")], [(True, 0.5, "a")],
    [(1, 1, "a")], [(1, True, "a")], [(1, math.nan, "a")], [(1, math.inf, "a")], [(1, 0.5, "é")],
    [(1, 0.5, 7)], [[1, 0.5, "a"]])] + [[]])
def test_inputs_outside_the_domain_refuse_before_launch(tmp_path, monkeypatch, menus):
    _stub(tmp_path, monkeypatch, code=3)
    with pytest.raises(ValueError, match="expected i64"):
        _fold(menus)


def _menu(rng):
    fmts = [f"T{rng.randrange(6)}" for _ in range(3)]
    costs = [0.0, -0.0, 0.1, 0.2, 0.30000000000000004, 1e-17]
    return [(rng.randrange(1, 9) * rng.choice((1, 1 << 40)),
             rng.choice(costs) if rng.random() < 0.4 else rng.uniform(-1.0, 3.0),
             rng.choice(fmts))
            for _ in range(rng.randrange(0, 30))]


def test_rust_fold_matches_python_on_random_menus(monkeypatch):
    rng = random.Random(5644)
    cases = int(os.environ.get("PQ_ALLOC_CANDIDATES_RS_CASES", "3000"))
    overflow = [[[(1 << 62, 0.5, "a")], [(1 << 62, 0.5, "b")]], [[(-(1 << 62), 0.5, "a")]] * 3,
                [[(1, 1e308, "a")], [(1, 1e308, "b")]], [[(1, -1e308, "a")], [(1, -1e308, "b")]]]
    refused = 0
    for case in range(cases + len(overflow)):
        menus = overflow[case - cases] if case >= cases else [_menu(rng) for _ in range(rng.randrange(1, 5))]
        pareto = rng.random() < 0.5
        monkeypatch.setattr(ac, "_GROUP_FOLD_MAX_PAIRS", rng.choice((50, 400, 8_000_000)))
        if case >= cases:
            with pytest.raises(ValueError, match="declined the fold"):
                ac._legacy_fused_frontier(menus, pareto, "group")
            continue
        expected = _outcome(menus, pareto, _reference)
        assert _outcome(menus, pareto) == expected, (case, menus, pareto)
        refused += isinstance(expected, str) and expected.startswith("AssertionError")
    print(f"parity: {cases} random + {len(overflow)} overflow cases, {refused} guard refusals, all identical")
    assert 0 < refused < cases
