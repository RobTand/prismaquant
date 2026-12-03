"""Bridge to the ``rust/crates/pq-alloc-candidates-rs`` fused-group fold (PQ #5644).

``allocator_candidates._legacy_fused_frontier`` is the reference. The binary
runs only when ``PQ_ALLOC_CANDIDATES_RS`` names it by absolute path and
``PQ_ALLOC_CANDIDATES_RS_SHA256`` pins its bytes. The bridge reads the file
once, hashes it, and executes those sealed bytes from a memfd.

The binary's domain is ``int`` bytes inside ``i64``, finite ``float`` costs,
ASCII ``str`` formats, and totals that stay inside both. Outside it the fold is
declined: :func:`fold` returns None and the caller runs the Python fold, which
gives its own result or exception. Any other refusal or a malformed reply
raises ``ValueError``.
"""
from __future__ import annotations

import json
import math
import os
import stat
import subprocess

from .contract_checks import strict_json_loads
from .digests import is_sha256hex
from .io_buffers import SealedBuffer, open_nofollow_directory

ENV = "PQ_ALLOC_CANDIDATES_RS"
PIN_ENV = "PQ_ALLOC_CANDIDATES_RS_SHA256"
REQUEST = "prismaquant.alloc_candidates.fold.request.v1"
RESULT = "prismaquant.alloc_candidates.fold.result.v1"
_HEADER = frozenset({"schema", "sizes", "refused", "declined", "rows", "members"})


def program() -> tuple[str, str] | None:
    """``(path, pin)`` from the environment, or None when neither is set."""
    path, pin = os.environ.get(ENV), os.environ.get(PIN_ENV)
    if path is None and pin is None:
        return None
    if not path or path.startswith("//") or os.path.normpath(path) != path or not os.path.isabs(path):
        raise ValueError(f"{ENV} must be the normalized absolute path of the binary, not {path!r}")
    if not is_sha256hex(pin):
        raise ValueError(f"{PIN_ENV} must be the binary's SHA-256 as 64 lowercase hex digits, not {pin!r}")
    return path, pin


def _sealed(path: str, pin: str) -> SealedBuffer:
    """The binary's bytes in a sealed memfd, refused unless they hash to ``pin``.

    No path component may be a symlink: each directory is opened with
    ``O_NOFOLLOW`` and the file itself with ``O_NOFOLLOW | O_NONBLOCK``.
    """
    directory = open_nofollow_directory(os.path.dirname(path))
    try:
        fd = os.open(os.path.basename(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                     dir_fd=directory)
    except BaseException:
        os.close(directory)
        raise
    try:
        os.close(directory)  # inside the try that owns fd, so a failed close cannot leak it
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{ENV} must name a regular file: {path}")
        binary = SealedBuffer(info.st_size)
        try:
            if not binary.fill(fd):
                raise ValueError(f"{path} changed size while it was read")
            if binary.seal() != pin:
                raise ValueError(f"{path} does not hash to {PIN_ENV}")
            binary.require_sealed()
        except BaseException:
            binary.close()
            raise
    finally:
        os.close(fd)
    return binary


def _in_domain(menus) -> bool:
    return bool(menus) and all(
        type(row) is tuple and len(row) == 3
        and type(row[0]) is int and -(1 << 63) <= row[0] < 1 << 63
        and type(row[1]) is float and math.isfinite(row[1])
        and type(row[2]) is str and row[2].isascii()
        for menu in menus for row in menu)


def fold(native, menus, pareto, max_pairs, label):
    """``(frontier, sizes, refused)``, or None to run the Python fold.

    ``native`` is :func:`program`'s pair. The binary is read and verified
    before the input is checked, so a bad pin refuses every input. ``refused``
    is the pair guard's two row counts or None.
    """
    binary = _sealed(*native)
    try:
        if not _in_domain(menus):
            return None
        request = json.dumps({"schema": REQUEST, "pareto": pareto, "max_pairs": max_pairs,
                              "menus": [[list(row) for row in menu] for menu in menus]},
                             allow_nan=False, separators=(",", ":"))
        fd = binary.dup_sealed_fd()
        try:
            child = subprocess.run([f"/proc/self/fd/{fd}"], input=request.encode(), pass_fds=(fd,),
                                   capture_output=True, check=False)
        finally:
            os.close(fd)
    finally:
        binary.close()
    if child.returncode:
        raise ValueError(f"{label}: {native[0]} exited {child.returncode}: "
                         f"{child.stderr.decode(errors='replace')[:2000]}")
    return _decode_reply(child.stdout, menus, pareto, max_pairs, f"{label}: {native[0]}")


def _reduced(menu, pareto) -> int:
    """How many rows of ``menu`` the fold keeps for one member (its reduction)."""
    if not pareto:
        return len(menu)
    best, kept = math.inf, 0
    for _, cost in sorted((row[0], row[1]) for row in menu):
        if cost < best:
            best, kept = cost, kept + 1
    return kept


def _decode_reply(stdout: bytes, menus, pareto, max_pairs, where):
    def bad(why):
        return ValueError(f"{where} sent an invalid reply: {why}")

    def counts(values):
        return all(type(v) is int and v >= 0 for v in values)

    newline = stdout.find(b"\n")
    if newline < 0:
        raise bad("no header line")
    try:
        header = strict_json_loads(stdout[:newline].decode("utf-8"), duplicate=lambda k: bad(f"duplicate {k!r}"),
                                   constant=lambda n: bad(f"constant {n}"))
        json.dumps(header, ensure_ascii=False).encode("utf-8")
    except UnicodeError as error:
        raise bad(f"header is not UTF-8 or holds a lone surrogate: {error}") from None
    if type(header) is not dict or header.keys() != _HEADER or header["schema"] != RESULT:
        raise bad(f"header {header!r}")
    sizes, refused, declined = header["sizes"], header["refused"], header["declined"]
    rows, width = header["rows"], len(menus)
    if not (counts((rows, header["members"])) and header["members"] == width and type(sizes) is list
            and 1 <= len(sizes) <= width and counts(sizes)):
        raise bad(f"counts {header!r}")
    reduced = [_reduced(menu, pareto) for menu in menus]
    if sizes[0] != reduced[0] or any(
            size > before * after if pareto else size != before * after
            for size, before, after in zip(sizes[1:], sizes, reduced[1:])):
        raise bad(f"sizes {sizes} do not follow from the menus")
    body = stdout[newline + 1:]
    if declined is not None or refused is not None:
        step = len(sizes)
        if body or rows or step == width or (declined is not None) == (refused is not None):
            raise bad(f"stop reply {header!r} with {len(body)} trailing bytes")
        if declined is not None:
            if type(declined) is not str or not declined:
                raise bad(f"decline {declined!r}")
            return None
        if not (type(refused) is list and len(refused) == 2 and counts(refused) and refused[0] == sizes[-1]
                and refused[1] == reduced[step] and refused[0] * refused[1] > max_pairs):
            raise bad(f"refusal {refused!r} for sizes {sizes}")
        return [], sizes, refused
    if len(sizes) != width or sizes[-1] != rows or len(body) != rows * (16 + 4 * width):
        raise bad(f"{len(body)} body bytes for {rows} x {width}, sizes {sizes}")
    # Native-endian columns from the same host: bytes, costs, then picks per member.
    view = memoryview(body)
    costs = view[8 * rows:16 * rows].cast("d").tolist()
    if not all(map(math.isfinite, costs)):
        raise bad("a non-finite cost")
    picks = view[16 * rows:].cast("I")
    names = []
    for j, menu in enumerate(menus):
        column = picks[j * rows:(j + 1) * rows].tolist()
        if column and max(column) >= len(menu):
            raise bad("a pick outside its menu")
        names.append([menu[i][2] for i in column])
    return list(zip(view[:8 * rows].cast("q").tolist(), costs, zip(*names))), sizes, None
