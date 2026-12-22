"""The native PPS draw of ``tessera_campaign_table`` (PQ #5661).

The bridge tests check that a misconfigured engine fails closed, and that the whole
configuration is read before any input. The differential tests run the engine that
``rust_engines.locate_engine`` finds and compare it with the Python reference over
randomized valid and invalid inputs, counting what the engine answered so a silent
decline cannot pass for parity. Differential checks raise ``AssertionError`` through
``_require``, not ``assert``, so ``python -O`` still runs them.
"""
from __future__ import annotations

import contextlib
from contextlib import ExitStack
import ctypes
import errno
import fcntl
import hashlib
import math
import os
import random
import sys
from unittest import mock

import pytest

from prismaquant import joint_quanta_rs as bridge, rust_engines
from prismaquant import tessera_campaign_table as tct

ENGINE = "PQ_JOINT_QUANTA_RS"
PIN, MODE = f"{ENGINE}_SHA256", f"{ENGINE}_MODE"
CASES = int(os.environ.get("PQ_JOINT_QUANTA_RS_CASES", "3000"))
REAL_ENV = dict(zip((ENGINE, PIN), rust_engines.locate_engine("pq-joint-quanta-rs")))


def _require(ok, message="differs from the Python reference"):
    if not ok:
        raise AssertionError(message)


def _outcome(call):
    try:
        return "ok", call()
    except Exception as exc:  # the type and the message are part of the contract
        return type(exc).__name__, str(exc)


def _reference(weights, want, seed, stack):
    names = sorted(weights)
    rest = [k for k in names if weights[k] > 0]
    if any(not math.isfinite(v) or v < 0 for v in weights.values()):
        raise RuntimeError("invalid weight")
    if want >= len(rest):
        return "census", rest
    certain = []
    while True:
        remaining = want - len(certain)
        total = sum(weights[k] for k in rest)
        pi = {k: remaining * weights[k] / total for k in rest}
        over = [k for k in rest if pi[k] >= 1]
        if not over:
            break
        certain.extend(over)
        rest = [k for k in rest if k not in over]
    if remaining == 1:
        raise RuntimeError("one random draw")
    stream = (int.from_bytes(digest[i:i+8], "big") / (1 << 64)
              for counter in range(len(names))
              for digest in [hashlib.sha256(f"{seed}:pps:{stack}:{counter}".encode()).digest()]
              for i in range(0, 32, 8))
    for i in reversed(range(1, len(rest))):
        j = min(i, int(next(stream) * (i + 1)))
        rest[i], rest[j] = rest[j], rest[i]
    start = next(stream) if remaining else None
    units, edge = certain.copy(), 0.0
    for k in rest:
        edge += pi[k]
        if len(units) < want and start + (len(units) - len(certain)) < (remaining if k == rest[-1] else edge):
            units.append(k)
    probabilities = {k: 1.0 if k in certain else pi.get(k, 0.0) for k in names}
    if abs(sum(probabilities.values()) - want) > 1e-9 or len(units) != want:
        raise RuntimeError("invalid sample")
    return "randomized_systematic_pps_with_take_all_v1", sorted(units), probabilities, sorted(certain), rest, start, remaining


@pytest.fixture
def clean(monkeypatch):
    for name in (ENGINE, PIN, MODE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(rust_engines, "_manifest_docs", lambda: ())
    monkeypatch.setattr(rust_engines, "_engines", {})
    return monkeypatch


@pytest.fixture
def real(clean):
    for name, value in REAL_ENV.items():
        clean.setenv(name, value)
    return clean


def test_the_python_mode_is_refused(clean):  # #6074
    clean.setenv(MODE, "python")
    with pytest.raises(RuntimeError, match=f"{MODE} must be one of auto, rust"):
        bridge.joint_quanta_engine()


def _config(tmp_path, make):
    """The environment of one bad configuration, built around a real file with its true pin."""
    # A valid library when there is one, so only the path can make a case refuse.
    blob = open(REAL_ENV[ENGINE], "rb").read() if make != "not_a_library" else b"not an ELF"
    (tmp_path / "real").mkdir()
    target = tmp_path / "real" / "engine.so"
    target.write_bytes(blob)
    (tmp_path / "link.so").symlink_to(target)
    (tmp_path / "linked").symlink_to(tmp_path / "real")
    os.mkfifo(tmp_path / "fifo.so")
    path, pin = str(target), hashlib.sha256(blob).hexdigest()
    paths = {"relative": "engine.so", "empty": "", "padded": f" {path}", "double_slash": f"/{path}",
             "dot": f"{tmp_path}/./real/engine.so", "dotdot": f"{tmp_path}/real/../real/engine.so",
             "trailing_slash": f"{path}/", "missing": f"{tmp_path}/absent.so", "symlink_leaf": f"{tmp_path}/link.so",
             "symlink_parent": f"{tmp_path}/linked/engine.so", "fifo": f"{tmp_path}/fifo.so",
             "directory": str(tmp_path)}
    env = {ENGINE: paths.get(make, path), PIN: pin}
    env[PIN] = {"short_pin": pin[:63], "upper_pin": pin.upper(), "wrong_digest": "0" * 64}.get(make, pin)
    if make == "path_only":
        del env[PIN]
    elif make == "pin_only":
        del env[ENGINE]
    elif make == "bad_mode":
        env[MODE] = "turbo"
    elif make in ("rust_alone", "auto_alone"):
        env = {MODE: make.split("_")[0]}
    elif make == "python_mode":
        env[MODE] = "python"
    return env


@pytest.mark.parametrize("make", [
    "relative", "empty", "padded", "double_slash", "dot", "dotdot", "trailing_slash", "missing", "symlink_leaf",
    "symlink_parent", "fifo", "directory", "path_only", "pin_only", "short_pin", "upper_pin", "wrong_digest",
    "not_a_library", "bad_mode", "rust_alone", "auto_alone", "python_mode"])
def test_a_misconfigured_engine_raises_before_any_input(clean, tmp_path, make):
    for name, value in _config(tmp_path, make).items():
        clean.setenv(name, value)
    refused = (RuntimeError, rust_engines.RustEnvError)
    with pytest.raises(refused, match=ENGINE):
        tct.draw_stack_sample({"a": 1.0, "b": math.nan}, 1, seed=1, stack="s")  # the reference: "must be finite"
    with pytest.raises(refused, match=ENGINE):
        tct.draw_stack_sample({}, 1, seed=1, stack="s")  # the reference would raise "no unit"
    with pytest.raises(refused, match=ENGINE):
        tct.draw_stack_sample({"a": 1.0}, 1, seed=1, stack="s")  # a census: no engine call is made


class _Lib:
    def __init__(self, code):
        self.code = code

    def pq_draw(self, *args):
        return self.code


@pytest.mark.parametrize("code", [-1, 2, 99])
def test_a_fault_code_raises_in_both_modes(code):
    native = bridge._Native(_Lib(code))
    with pytest.raises(RuntimeError, match="faulted"):
        native.draw([1.0] * 4, 2, 1, "s")


@pytest.mark.parametrize("mode", ["auto", "rust"])
def test_a_decline_raises_in_both_modes(real, mode):
    real.setenv(MODE, mode)
    real.setattr(bridge, "_libraries", {tuple(REAL_ENV.values()): _Lib(1)})
    with pytest.raises(RuntimeError, match="declined"):
        tct.draw_stack_sample(dict.fromkeys("abcd", 1.0), 2, seed=7, stack="s")


class _Reply:
    """A library that answers OK with the reply it was built with, written through the caller's buffers."""

    def __init__(self, **changes):
        self.reply = dict(pi=[.5] * 4, flags=[2, 0, 2, 0], perm=[3, 1, 0, 2], meta=[4, 2, 1], start=[.3])
        self.reply.update(changes)

    def pq_draw(self, sizes, n, want, prefix, plen, pi, flags, perm, meta, start):
        for address, kind, key in ((pi, ctypes.c_double, "pi"), (flags, ctypes.c_ubyte, "flags"),
                                   (perm, ctypes.c_uint32, "perm"), (meta, ctypes.c_int64, "meta"),
                                   (start, ctypes.c_double, "start")):
            values = self.reply[key]
            (kind * len(values)).from_address(address)[:] = values
        return 0


def test_a_sound_reply_is_accepted_and_every_malformed_one_raises():
    native = bridge._Native(_Reply())
    pi, certainty, order, start, remaining, drawn = native.draw([1.0] * 4, 2, 1, "s")
    _require(drawn == [0, 2] and order == [3, 1, 0, 2] and start == .3 and remaining == 2 and not certainty)
    bad = {"negative random draws, empty permutation, no start":
               dict(pi=[1, 1, 0, 0], flags=[3, 3, 0, 0], perm=[0, 0], meta=[0, -77, 0], start=[0]),
           "no start while draws remain": dict(meta=[4, 2, 0], start=[0]),
           "start of one": dict(start=[1.0]), "start below zero": dict(start=[-.1]),
           "permutation repeats": dict(perm=[3, 3, 0, 2]), "permutation out of range": dict(perm=[3, 1, 0, 9]),
           "permutation too short": dict(perm=[3, 1, 0, 0], meta=[3, 2, 1]),
           "random draws disagree": dict(meta=[4, 1, 1]),
           "a single random draw, which Python refuses": dict(
               pi=[1.0, 1 / 3, 1 / 3, 1 / 3], flags=[3, 2, 0, 0], perm=[3, 1, 2, 0], meta=[3, 1, 1]), "pi leaves [0, 1]": dict(pi=[1.5, -.5, .5, .5]),
           "a drawn count that is not want": dict(flags=[2, 2, 2, 0]),
           "certainty without unit probability": dict(pi=[.5, .5, .5, .5], flags=[3, 0, 2, 0], meta=[3, 1, 1])}
    for name, changes in bad.items():
        with pytest.raises(RuntimeError, match=f"{ENGINE} pq_draw returned a malformed reply"):
            bridge._Native(_Reply(**changes)).draw([1.0] * 4, 2, 1, "s")


def _weights(rng):
    n = rng.randint(2, 300)
    shape = rng.choice(["lognormal", "equal", "zeros", "wide", "ties", "tiny"])
    draw = {"lognormal": lambda: rng.lognormvariate(0, 1.5), "equal": lambda: 3.0,
            "zeros": lambda: rng.choice([0.0, 0.0, rng.random()]), "ties": lambda: float(rng.randint(1, 4)),
            "wide": lambda: 10.0 ** rng.uniform(-300, 300), "tiny": lambda: rng.random() * 1e-320}[shape]
    weights = {f"e{index:04d}" if rng.random() < .9 else f"é{index}☃": draw() for index in range(n)}
    if rng.random() < .04:
        weights[rng.choice(list(weights))] = rng.choice([math.nan, math.inf, -1.0])
    return weights


def test_draw_matches_the_reference_on_random_stacks(real, monkeypatch):
    rng, answered, refused, census, eligible = random.Random(5661), 0, 0, 0, 0
    real_draw = bridge._Native.draw

    def counting(self, *args):
        nonlocal answered
        got = real_draw(self, *args)
        answered += got is not None
        return got

    monkeypatch.setattr(bridge._Native, "draw", counting)
    for _ in range(CASES):
        weights, want = _weights(rng), rng.choice([1, 2, 3, 8, 32, rng.randint(1, 120), 400])
        seed, stack = rng.choice([0, 7, -3, 2 ** 70, 17, 3]), rng.choice(["s", "layer.12.experts", "é☃"])
        call = lambda: tct.draw_stack_sample(weights, want, seed=seed, stack=stack)
        expected = _outcome(lambda: _reference(weights, want, seed, stack))
        outcome, result = _outcome(call)
        _require(outcome == expected[0])
        if outcome == "ok":
            fields = ("method", "units", "inclusion_probability", "certainty", "permutation", "start", "random_draws")
            _require(tuple(result[f] for f in fields[:len(expected[1])]) == expected[1])
        refused += expected[0] != "ok"
        census += expected[0] == "ok" and expected[1][0] == "census"
        eligible += expected[0] == "ok" and expected[1][0] != "census" and type(seed) is int
    print(f"pq-joint-quanta-rs draw parity: {CASES} cases, {eligible} eligible and answered by the engine "
          f"({answered} native replies), {census} census, {refused} refused by the reference")
    _require(answered == eligible > CASES // 5, "the engine did not answer every eligible draw")


class _NegativeFloat(float):
    """Compares unlike the float it holds."""

    def __lt__(self, other):
        return True


class _Name(str):
    pass


class _OrderedWeights(dict):
    def __getitem__(self, key):
        raise AssertionError("the draw must use the weights it validated")


class _DriftingSeed(int):
    """An int whose value moves every time Python reads it."""

    reads = 0

    def __int__(self):
        _DriftingSeed.reads += 1
        return _DriftingSeed.reads


def _ineligible():
    """Calls the reference runs one way and an engine that read the values once would run another."""
    def draw(**changes):
        weights = {f"e{i}": 1.0 + i for i in range(9)}
        return lambda: tct.draw_stack_sample(weights, 3, **{"seed": 7, "stack": "s", **changes})

    def with_weights(weights, n=3):
        return lambda: tct.draw_stack_sample(weights, n, seed=7, stack="s")

    base = {f"e{i}": 1.0 + i for i in range(9)}
    return {"a bool seed": draw(seed=True), "an int stack name": draw(stack=5),
            "a stack name with a lone surrogate": draw(stack="\ud800"),
            "a seed that drifts when read": lambda: (setattr(_DriftingSeed, "reads", 0), draw(seed=_DriftingSeed(7))())[1],
            "a float-subclass weight": with_weights({**base, "e3": _NegativeFloat(4.0)}),
            "an int weight": with_weights({**base, "e3": 4}),
            "a bool count": with_weights(base, True),
            "a str-subclass expert id": with_weights({_Name("e0"): 1.0, **{k: v for k, v in base.items() if k != "e0"}}),
            "an int expert id": with_weights({i: 1.0 + i for i in range(9)}),
            "a dict subclass": with_weights(_OrderedWeights(base))}


@pytest.mark.parametrize("name", list(_ineligible()))
def test_values_that_can_change_between_reads_never_reach_the_engine(real, name):
    for mode in ("auto", "rust"):
        real.setenv(MODE, mode)
        if name in ("an int weight", "a dict subclass"):
            assert _ineligible()[name]() == tct.draw_stack_sample(
                {f"e{i}": i + 1.0 for i in range(9)}, 3, seed=7, stack="s")
        else:
            with pytest.raises(RuntimeError, match="declined"):
                _ineligible()[name]()


def test_unrepresentable_integer_weight_is_refused_before_a_census(real):
    with pytest.raises(RuntimeError, match="size weights must be finite"):
        tct.draw_stack_sample({"a": 10**400}, 1, seed=7, stack="s")


def test_rust_mode_raises_on_a_decline_and_answers_what_it_proves(real):
    real.setenv(MODE, "rust")
    with pytest.raises(RuntimeError, match="declined"):
        tct.draw_stack_sample({"a": 1.0, "b": 2.0, "c": 3.0}, 2, seed=1, stack="s")  # one random draw left: the reference refuses
    weights = {f"e{i}": 1.0 + i for i in range(9)}
    assert tct.draw_stack_sample(weights, 3, seed=1, stack="s")["units"] == _reference(weights, 3, 1, "s")[1]


def test_the_library_faults_on_bad_buffers_instead_of_crashing_or_writing(real):
    lib = bridge.joint_quanta_engine()._lib
    _require(lib.pq_draw(None, 4, 2, None, 0, None, None, None, None, None) == -1)
    sizes, flags, order = (ctypes.c_double * 4)(1, 1, 1, 1), (ctypes.c_ubyte * 4)(), (ctypes.c_uint32 * 4)()
    meta, start, prefix = (ctypes.c_int64 * 3)(), (ctypes.c_double * 1)(), (ctypes.c_ubyte * 2)(1, 2)
    shared = (ctypes.c_double * 4)()
    address = ctypes.addressof

    def call(pi, flags_, start_):
        return lib.pq_draw(address(sizes), 4, 2, address(prefix), 2, pi, flags_, address(order), address(meta), start_)

    _require(call(address(shared), address(shared), address(start)) == -1, "out_flags inside out_pi")
    _require(call(address(shared), address(flags), address(shared) + 8) == -1, "out_start inside out_pi")
    _require(call(address(sizes), address(flags), address(start)) == -1, "out_pi over the sizes")
    _require(not any(shared) and not any(flags), "an overlapping call wrote")
    _require(call(address(shared), address(flags), address(start)) == 0, "disjoint buffers are answered")


def test_the_library_loads_from_a_sealed_memfd_never_a_temp_file(real, monkeypatch):
    monkeypatch.setattr(bridge, "_libraries", {})
    with mock.patch("tempfile.mkdtemp", side_effect=AssertionError("a temp directory was made")):
        _require(bridge.joint_quanta_engine() is not None)


def test_a_memfd_is_sealed_against_writes():
    with ExitStack() as stack:
        descriptor = rust_engines._open_owned(stack, rust_engines._memfd, "pq-joint-quanta-rs", rust_engines._MFD)
        os.write(descriptor, b"x")
        fcntl.fcntl(descriptor, rust_engines._F_ADD_SEALS, rust_engines._SEALS)
        with pytest.raises(OSError):
            os.write(descriptor, b"y")


class _LyingKind(type):
    """A metaclass whose instances compare equal to anything, as ``type(x) in (list, tuple)`` would trust."""

    def __eq__(cls, other):
        return True

    __hash__ = type.__hash__


class _LyingList(list, metaclass=_LyingKind):
    pass


def test_a_sequence_with_a_lying_metaclass_is_not_exact():
    native = bridge._Native(_Lib(0))
    for sizes in (_LyingList([1.0] * 4), _FloatList([1.0] * 4), [1.0, _NegativeFloat(1.0)]):
        with pytest.raises(RuntimeError, match="declined"):
            native.draw(sizes, 2, 1, "s")


class _FloatList(list):
    pass


LOADER_FILES = (bridge.__file__, rust_engines.__file__)  # the bridge's call and the loader that it shares


def _created(memfds, make=rust_engines._memfd):
    """``rust_engines._memfd``, recording each descriptor that it makes."""
    def create(*arguments):
        descriptor = make(*arguments)
        descriptor < 0 or memfds.append(descriptor)  # a kernel that refuses MFD_EXEC returns a negative number
        return descriptor
    return create


def _audit(events, kept=()):
    """Every descriptor a run opened was closed exactly once, except those a load reserved in ``_SEALED``."""
    held = set()
    for kind, descriptor in events:
        _require(kind == "open" and descriptor not in held or kind == "close" and descriptor in held,
                 f"descriptor {descriptor} {kind} twice")
        held.symmetric_difference_update({descriptor})
    _require(held == set(kept), f"descriptors still open: {held}, recorded {kept}; events {events}")
    for _, descriptor in events:
        if descriptor not in kept:
            with pytest.raises(OSError) as raised:
                os.fstat(descriptor)
            _require(raised.value.errno == errno.EBADF)


def test_an_interrupt_at_any_line_neither_leaks_nor_double_closes_a_descriptor(tmp_path):
    (tmp_path / "d").mkdir()
    target = tmp_path / "d" / "engine.so"
    target.write_bytes(b"not an ELF")
    path, pin = str(target), hashlib.sha256(b"not an ELF").hexdigest()
    real_open, real_close, real_memfd = os.open, os.close, rust_engines._memfd
    for stop in range(1, 600):
        events, lines = [], [0]
        reserved = set(rust_engines.sealed_cdylib_fds())

        def opened(function):
            def inner(*args, **kwargs):
                descriptor = function(*args, **kwargs)
                events.append(("open", descriptor)) if descriptor >= 0 else None
                return descriptor
            return inner

        def close(descriptor):
            real_close(descriptor)
            events.append(("close", descriptor))

        def trace(frame, event, argument):
            def local(frame, event, argument):
                lines[0] += event == "line"
                if event == "line" and lines[0] == stop:
                    raise KeyboardInterrupt
                return local
            return local if frame.f_code.co_filename in LOADER_FILES else None

        interrupted = False
        with mock.patch.object(os, "open", opened(real_open)), mock.patch.object(os, "close", close), \
                mock.patch.object(rust_engines, "_memfd", opened(real_memfd)):
            sys.settrace(trace)
            try:
                bridge._jq_load_library(path, pin)
            except KeyboardInterrupt:
                interrupted = True
            except RuntimeError:
                pass  # the run finished: the file is not a library, and its memfd was given back
            finally:
                sys.settrace(None)
        # An interrupt after the ownership flip may leave an unmapped memfd open and recorded: safe, and
        # the only leak the design allows. Nothing else may stay open.
        kept = [fd for fd in rust_engines.sealed_cdylib_fds() if fd not in reserved]
        _audit(events, kept)
        for descriptor in kept:
            real_close(descriptor)
        for memfd, state in rust_engines._SEALED.values():  # release the reservations this run made
            state[1] = state[1] and not set(memfd) & set(kept)
        if not interrupted:
            _require(not kept, "a finished rollback left its memfd recorded")
            return
    raise AssertionError("an uninterrupted load never completed")


def _real_library(tmp_path):
    blob = open(REAL_ENV[ENGINE], "rb").read()
    (tmp_path / "real.so").write_bytes(blob)
    return str(tmp_path / "real.so"), hashlib.sha256(blob).hexdigest()


def _foreign_library(tmp_path):
    """A genuine ELF shared object that exports no ``pq_abi_version``: the C library's math library."""
    candidates = ["/lib/x86_64-linux-gnu/libm.so.6", "/usr/lib/x86_64-linux-gnu/libm.so.6",
                  "/lib/aarch64-linux-gnu/libm.so.6", "/usr/lib64/libm.so.6", "/lib64/libm.so.6"]
    source = next((os.path.realpath(c) for c in candidates if os.path.exists(c)), None)
    if source is None:
        pytest.skip("no libm.so.6 to use as a foreign shared object")
    blob = open(source, "rb").read()
    (tmp_path / "foreign.so").write_bytes(blob)
    return str(tmp_path / "foreign.so"), hashlib.sha256(blob).hexdigest()


def _is_open(descriptor):
    try:
        os.fstat(descriptor)
    except OSError:
        return False
    return True


def _is_mapped(descriptor):
    try:
        ctypes.CDLL(f"/proc/self/fd/{descriptor}", mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
    except OSError:
        return False
    return True


def test_the_ownership_flip_reserves_the_slot_at_once():
    """``state.reverse()`` alone makes a registered slot show up in ``sealed_cdylib_fds()``, and back again."""
    memfd, state = [7], [1, 0]
    with mock.patch.object(rust_engines, "_SEALED", {0: (memfd, state)}):
        _require(rust_engines.sealed_cdylib_fds() == ())
        state.reverse()
        _require(rust_engines.sealed_cdylib_fds() == (7,))
        state.reverse()
        _require(rust_engines.sealed_cdylib_fds() == ())


def test_a_library_never_answers_for_another_and_a_failed_load_gives_its_memfd_back(tmp_path):
    real, foreign = _real_library(tmp_path), _foreign_library(tmp_path)
    for order in ((foreign, real), (real, foreign)):
        for load in order:
            if load is foreign:  # a stale handle of the real library would make this load succeed
                with pytest.raises(RuntimeError, match="lacks an expected export"):
                    bridge._jq_load_library(*load)
            else:
                _require(bridge._jq_load_library(*load).pq_abi_version() == bridge._ABI_VERSION)
    sealed, opened, closed = len(rust_engines.sealed_cdylib_fds()), [], []
    real_dlclose = rust_engines._dlclose

    def counting(lib):
        closed.append(lib)
        return real_dlclose(lib)

    with mock.patch.object(rust_engines, "_memfd", _created(opened)), \
            mock.patch.object(rust_engines, "_dlclose", counting), mock.patch.object(bridge, "_ABI_VERSION", 99), \
            pytest.raises(RuntimeError, match="reports ABI"):
        bridge._jq_load_library(*real)
    _require(len(rust_engines.sealed_cdylib_fds()) == sealed and len(closed) == 1, "a failed load stayed registered")
    _require(not _is_open(opened[0]) and not _is_mapped(opened[0]))


def test_an_interrupt_right_after_dlopen_maps_the_library_keeps_its_memfd_open_and_recorded(tmp_path):
    real, foreign = _real_library(tmp_path), _foreign_library(tmp_path)
    real_cdll, memfds, before = ctypes.CDLL, [], set(rust_engines.sealed_cdylib_fds())

    def maps_then_is_interrupted(name, *args, **kwargs):
        library = real_cdll(name, *args, **kwargs)
        if isinstance(name, str) and name.startswith("/proc/self/fd/"):
            raise KeyboardInterrupt
        return library

    with mock.patch.object(rust_engines, "_memfd", _created(memfds)), \
            mock.patch.object(ctypes, "CDLL", maps_then_is_interrupted), pytest.raises(KeyboardInterrupt):
        bridge._jq_load_library(*real)
    _require(_is_open(memfds[0]) and _is_mapped(memfds[0]), "the mapped library lost its memfd")
    _require(set(rust_engines.sealed_cdylib_fds()) - before == set(memfds), "the memfd was not reserved")
    with pytest.raises(RuntimeError, match="lacks an expected export"):  # not handed the mapped library
        bridge._jq_load_library(*foreign)
    _require(bridge._jq_load_library(*real).pq_abi_version() == bridge._ABI_VERSION)


@pytest.mark.parametrize("fails", [True, False], ids=["rolled-back", "kept"])
def test_a_load_interrupted_at_any_line_never_maps_a_library_without_a_reserved_memfd(tmp_path, fails):
    """Every line of the loader and, once the memfd exists, of contextlib's unwinding is interrupted in turn.

    ``fails`` forces the library's own validation to fail after it is mapped (the rollback, with the real
    ``dlclose``); otherwise the load succeeds and keeps its mapping.
    """
    real = _real_library(tmp_path)
    for stop in range(1, 3000):
        memfds, lines = [], [0]

        def trace(frame, event, argument):
            def local(frame, event, argument):
                lines[0] += event == "line"
                if event == "line" and lines[0] == stop:
                    raise KeyboardInterrupt
                return local
            own = frame.f_code.co_filename in LOADER_FILES
            return local if own or frame.f_code.co_filename == contextlib.__file__ and memfds else None

        interrupted = False
        with mock.patch.object(bridge, "_ABI_VERSION", 99 if fails else bridge._ABI_VERSION), \
                mock.patch.object(rust_engines, "_memfd", _created(memfds)):
            sys.settrace(trace)
            try:
                bridge._jq_load_library(*real)
            except KeyboardInterrupt:
                interrupted = True
            except RuntimeError:
                pass  # the run finished
            finally:
                sys.settrace(None)
        for descriptor in memfds:
            _require(not _is_mapped(descriptor) or _is_open(descriptor) and descriptor in rust_engines.sealed_cdylib_fds(),
                     f"stop {stop}: memfd {descriptor} is mapped but closed or not reserved")
            if not interrupted:
                _require(_is_open(descriptor) == _is_mapped(descriptor) == (not fails), "a finished load is inconsistent")
        if not interrupted:
            break
    else:
        raise AssertionError("an uninterrupted load never completed")
    _require(bridge._jq_load_library(*real).pq_abi_version() == bridge._ABI_VERSION, "a later load failed")
