"""The optional native PPS draw of ``tessera_campaign_table`` (PQ #5661).

The bridge tests run everywhere: a configured engine fails closed, and the whole
configuration is read before any input. The differential tests need the real library
(``PQ_JOINT_QUANTA_RS`` and its pin) and compare it with the Python reference over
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
REAL_ENV = {k: os.environ[k] for k in (ENGINE, PIN) if k in os.environ}
REAL = pytest.mark.skipif(ENGINE not in REAL_ENV, reason="needs the built engine")


def _require(ok, message="differs from the Python reference"):
    if not ok:
        raise AssertionError(message)


def _outcome(call):
    try:
        return "ok", call()
    except Exception as exc:  # the type and the message are part of the contract
        return type(exc).__name__, str(exc)


def _reference(call):
    with mock.patch.object(tct.joint_quanta_rs, "joint_quanta_engine", lambda: None):
        return _outcome(call)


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


def test_python_mode_runs_the_reference(clean):
    clean.setenv(MODE, "python")
    _require(bridge.joint_quanta_engine() is None)
    _require(tct.draw_stack_sample(dict.fromkeys("abcd", 1.0), 2, seed=1, stack="s")["method"])


def _config(tmp_path, make):
    """The environment of one bad configuration, built around a real file with its true pin."""
    # A valid library when there is one, so only the path can make a case refuse.
    blob = open(REAL_ENV[ENGINE], "rb").read() if ENGINE in REAL_ENV and make != "not_a_library" else b"not an ELF"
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
    elif make == "python_bad_path":
        env = {MODE: "python", ENGINE: "engine.so", PIN: pin}
    return env


@pytest.mark.parametrize("make", [
    "relative", "empty", "padded", "double_slash", "dot", "dotdot", "trailing_slash", "missing", "symlink_leaf",
    "symlink_parent", "fifo", "directory", "path_only", "pin_only", "short_pin", "upper_pin", "wrong_digest",
    "not_a_library", "bad_mode", "rust_alone", "auto_alone", "python_bad_path"])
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


def test_python_mode_checks_syntax_but_loads_nothing(clean, tmp_path):
    for name, value in {MODE: "python", ENGINE: f"{tmp_path}/absent.so", PIN: "0" * 64}.items():
        clean.setenv(name, value)
    with mock.patch.object(bridge, "_jq_load_library", side_effect=AssertionError("loaded in python mode")):
        _require(bridge.joint_quanta_engine() is None)
        _require(tct.draw_stack_sample(dict.fromkeys("abcd", 1.0), 2, seed=1, stack="s")["method"])


class _Lib:
    def __init__(self, code):
        self.code = code

    def pq_draw(self, *args):
        return self.code


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("code", [-1, 2, 99])
def test_a_fault_code_raises_in_both_modes(code, strict):
    native = bridge._Native(_Lib(code), strict)
    with pytest.raises(RuntimeError, match="faulted"):
        native.draw([1.0] * 4, 2, 1, "s")


def test_a_decline_hands_back_in_auto_and_raises_in_rust():
    auto, strict = bridge._Native(_Lib(1)), bridge._Native(_Lib(1), True)
    _require(auto.draw([1.0] * 4, 2, 1, "s") is None)
    with pytest.raises(RuntimeError, match="declined"):
        strict.draw([1.0] * 4, 2, 1, "s")
    with pytest.raises(RuntimeError, match="declined"):
        strict.draw([1.0] * 4, 2, True, "s")  # ineligible type, before any call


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


@pytest.mark.parametrize("strict", [False, True])
def test_a_sound_reply_is_accepted_and_every_malformed_one_raises(strict):
    native = bridge._Native(_Reply(), strict)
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
            bridge._Native(_Reply(**changes), strict).draw([1.0] * 4, 2, 1, "s")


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


@REAL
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
        seed, stack = rng.choice([0, 7, -3, 2 ** 70, True, 3.9]), rng.choice(["s", "layer.12.experts", "é☃"])
        call = lambda: tct.draw_stack_sample(weights, want, seed=seed, stack=stack)
        expected = _reference(call)
        _require(_outcome(call) == expected)
        refused += expected[0] != "ok"
        census += expected[0] == "ok" and expected[1]["method"] == "census"
        eligible += expected[0] == "ok" and expected[1]["method"] != "census" and type(seed) is int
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
    pass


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


@REAL
@pytest.mark.parametrize("name", list(_ineligible()))
def test_values_that_can_change_between_reads_never_reach_the_engine(real, name):
    expected = _reference(_ineligible()[name])
    _require(_outcome(_ineligible()[name]) == expected, "auto mode differs from the reference")
    real.setenv(MODE, "rust")
    with pytest.raises(RuntimeError, match="declined"):
        _ineligible()[name]()


@REAL
def test_rust_mode_raises_on_a_decline_and_answers_what_it_proves(real):
    real.setenv(MODE, "rust")
    with pytest.raises(RuntimeError, match="declined"):
        tct.draw_stack_sample({"a": 1.0, "b": 2.0, "c": 3.0}, 2, seed=1, stack="s")  # one random draw left: the reference refuses
    weights = {f"e{i}": 1.0 + i for i in range(9)}
    _require(tct.draw_stack_sample(weights, 3, seed=1, stack="s") == _reference(
        lambda: tct.draw_stack_sample(weights, 3, seed=1, stack="s"))[1])


@REAL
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


@REAL
def test_the_library_loads_from_a_sealed_memfd_never_a_temp_file(real, monkeypatch):
    monkeypatch.setattr(bridge, "_libraries", {})
    with mock.patch("tempfile.mkdtemp", side_effect=AssertionError("a temp directory was made")):
        _require(bridge.joint_quanta_engine() is not None)


def test_a_memfd_is_sealed_against_writes():
    with ExitStack() as stack:
        creator, arguments = bridge._jq_memfd_creator()
        descriptor = bridge._jq_open_owned(stack, creator, *arguments)
        os.write(descriptor, b"x")
        fcntl.fcntl(descriptor, bridge._F_ADD_SEALS, bridge._SEALS)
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
    _require(not bridge._jq_exactly(_LyingList([1.0] * 4), float) and not bridge._jq_exactly(_FloatList([1.0] * 4), float))
    _require(native.draw(_LyingList([1.0] * 4), 2, 1, "s") is None and native.draw(_FloatList([1.0] * 4), 2, 1, "s") is None)
    _require(not bridge._jq_exactly([1.0, _NegativeFloat(1.0)], float))


class _FloatList(list):
    pass


def _audit(events, kept=()):
    """Every descriptor a run opened was closed exactly once, except those a load reserved in ``_JQ_SEALED``."""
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
    real_open, real_close = os.open, os.close
    creator, arguments = bridge._jq_memfd_creator()
    for stop in range(1, 600):
        events, lines = [], [0]
        reserved = set(bridge._jq_sealed_fds())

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
            return local if frame.f_code.co_filename == bridge.__file__ else None

        interrupted = False
        with mock.patch.object(os, "open", opened(real_open)), mock.patch.object(os, "close", close), \
                mock.patch.object(bridge, "_jq_memfd_creator", lambda: (opened(creator), arguments)):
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
        kept = [fd for fd in bridge._jq_sealed_fds() if fd not in reserved]
        _audit(events, kept)
        for descriptor in kept:
            real_close(descriptor)
        for memfd, state in bridge._JQ_SEALED:  # release the reservations this run made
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
    """``state.reverse()`` alone makes a registered slot show up in ``_jq_sealed_fds()``, and back again."""
    memfd, state = [7], [1, 0]
    with mock.patch.object(bridge, "_JQ_SEALED", [(memfd, state)]):
        _require(bridge._jq_sealed_fds() == ())
        state.reverse()
        _require(bridge._jq_sealed_fds() == (7,))
        state.reverse()
        _require(bridge._jq_sealed_fds() == ())


@REAL
def test_a_library_never_answers_for_another_and_a_failed_load_gives_its_memfd_back(tmp_path):
    real, foreign = _real_library(tmp_path), _foreign_library(tmp_path)
    for order in ((foreign, real), (real, foreign)):
        for load in order:
            if load is foreign:  # a stale handle of the real library would make this load succeed
                with pytest.raises(RuntimeError, match="lacks an expected export"):
                    bridge._jq_load_library(*load)
            else:
                _require(bridge._jq_load_library(*load).pq_abi_version() == bridge._ABI_VERSION)
    sealed, opened, closed = len(bridge._jq_sealed_fds()), [], []
    creator, arguments = bridge._jq_memfd_creator()

    def recording(*args):
        opened.append(creator(*args))
        return opened[-1]

    real_dlclose = bridge._jq_dlclose

    def counting(lib):
        closed.append(lib)
        return real_dlclose(lib)

    with mock.patch.object(bridge, "_jq_memfd_creator", lambda: (recording, arguments)), \
            mock.patch.object(bridge, "_jq_dlclose", counting), mock.patch.object(bridge, "_ABI_VERSION", 99), \
            pytest.raises(RuntimeError, match="reports ABI"):
        bridge._jq_load_library(*real)
    _require(len(bridge._jq_sealed_fds()) == sealed and len(closed) == 1, "a failed load stayed registered")
    _require(not _is_open(opened[0]) and not _is_mapped(opened[0]))


@REAL
def test_an_interrupt_right_after_dlopen_maps_the_library_keeps_its_memfd_open_and_recorded(tmp_path):
    real, foreign = _real_library(tmp_path), _foreign_library(tmp_path)
    real_cdll, memfds, before = ctypes.CDLL, [], set(bridge._jq_sealed_fds())
    creator, arguments = bridge._jq_memfd_creator()

    def recording(*args):
        memfds.append(creator(*args))
        return memfds[-1]

    def maps_then_is_interrupted(name, *args, **kwargs):
        library = real_cdll(name, *args, **kwargs)
        if isinstance(name, str) and name.startswith("/proc/self/fd/"):
            raise KeyboardInterrupt
        return library

    with mock.patch.object(bridge, "_jq_memfd_creator", lambda: (recording, arguments)), \
            mock.patch.object(bridge.ctypes, "CDLL", maps_then_is_interrupted), pytest.raises(KeyboardInterrupt):
        bridge._jq_load_library(*real)
    _require(_is_open(memfds[0]) and _is_mapped(memfds[0]), "the mapped library lost its memfd")
    _require(set(bridge._jq_sealed_fds()) - before == set(memfds), "the memfd was not reserved")
    with pytest.raises(RuntimeError, match="lacks an expected export"):  # not handed the mapped library
        bridge._jq_load_library(*foreign)
    _require(bridge._jq_load_library(*real).pq_abi_version() == bridge._ABI_VERSION)


def _reserved():
    """How many memfds are reserved: ``_jq_sealed_fds()``, or the registry's size where only that exists."""
    return len(bridge._jq_sealed_fds()) if hasattr(bridge, "_jq_sealed_fds") else len(bridge._JQ_SEALED)


def _is_reserved(descriptor, count):
    """That very descriptor is reserved; where only the old registry exists, that it grew."""
    return descriptor in bridge._jq_sealed_fds() if hasattr(bridge, "_jq_sealed_fds") else len(bridge._JQ_SEALED) > count


@REAL
@pytest.mark.parametrize("fails", [True, False], ids=["rolled-back", "kept"])
def test_a_load_interrupted_at_any_line_never_maps_a_library_without_a_reserved_memfd(tmp_path, fails):
    """Every line of the loader and, once the memfd exists, of contextlib's unwinding is interrupted in turn.

    ``fails`` forces the library's own validation to fail after it is mapped (the rollback, with the real
    ``dlclose``); otherwise the load succeeds and keeps its mapping.
    """
    real = _real_library(tmp_path)
    creator, arguments = bridge._jq_memfd_creator()
    for stop in range(1, 3000):
        memfds, lines, count = [], [0], _reserved()

        def recording(*args):
            memfds.append(creator(*args))
            return memfds[-1]

        def trace(frame, event, argument):
            def local(frame, event, argument):
                lines[0] += event == "line"
                if event == "line" and lines[0] == stop:
                    raise KeyboardInterrupt
                return local
            own = frame.f_code.co_filename == bridge.__file__
            return local if own or frame.f_code.co_filename == contextlib.__file__ and memfds else None

        interrupted = False
        with mock.patch.object(bridge, "_ABI_VERSION", 99 if fails else bridge._ABI_VERSION), \
                mock.patch.object(bridge, "_jq_memfd_creator", lambda: (recording, arguments)):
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
            _require(not _is_mapped(descriptor) or _is_open(descriptor) and _is_reserved(descriptor, count),
                     f"stop {stop}: memfd {descriptor} is mapped but closed or not reserved")
            if not interrupted:
                _require(_is_open(descriptor) == _is_mapped(descriptor) == (not fails), "a finished load is inconsistent")
        if not interrupted:
            break
    else:
        raise AssertionError("an uninterrupted load never completed")
    _require(bridge._jq_load_library(*real).pq_abi_version() == bridge._ABI_VERSION, "a later load failed")
