"""Check the shipcard bridge, its refusals and byte-level results on random trees."""
from __future__ import annotations

import errno
import gc
import hashlib
import json
import math
import os
import random
import stat
import struct
import subprocess
import sys
from collections import Counter
from io import BytesIO
from types import SimpleNamespace

import pytest

from prismaquant import shipcard, shipcard_rs
from prismaquant.rust_engines import RustEnvError, locate_engine

D = "a" * 64


def _engine(tmp_path, monkeypatch, reply, code=0, name="engine"):
    """A stub engine that prints ``reply`` (bytes, text or JSON) and exits ``code``, pinned."""
    raw = reply if isinstance(reply, bytes) else (reply if isinstance(reply, str) else json.dumps(reply)).encode()
    script = tmp_path / name
    script.write_text("#!/bin/sh\ncat >/dev/null\nprintf '" + "".join(f"\\{b:03o}" for b in raw) + f"'\nexit {code}\n")
    script.chmod(0o755)
    monkeypatch.setenv(shipcard_rs.ENGINE, str(script))
    monkeypatch.setenv(shipcard_rs.PIN, hashlib.sha256(script.read_bytes()).hexdigest())
    monkeypatch.delenv("PQ_SHIPCARD_RS_MODE", raising=False)
    return script


@pytest.mark.parametrize("op,reply,code,mode,expected", [
    ("identity", {"status": "declined", "reason": "symlink"}, 0, "", "declined: symlink"),
    ("identity", {"status": "ok", "result": [D]}, 0, "compare", "unknown PQ_SHIPCARD_RS_MODE"),
    ("identity", {"status": "ok", "result": [D]}, 0, "", "fast"),
    ("identity", {"status": "ok"}, 0, "", "outside the contract"),
    ("identity", {}, 2, "", "exited 2"),
    ("identity", "not json", 0, "", "failed"),
    ("identity", b"\xff", 0, "", "failed: UnicodeDecodeError"),
    ("identity", '{"status":"ok","status":"ok","result":[]}', 0, "", "duplicate key"),
    ("identity", '{"status":"ok","result":NaN}', 0, "", "nonfinite constant"),
    ("identity", [], 0, "", "outside the contract"),
    ("identity", {"status": "declined", "reason": None}, 0, "", "outside the contract"),
    ("identity", {"status": "declined", "reason": ""}, 0, "", "outside the contract"),
    ("identity", '{"status":"declined","reason":"\\ud800"}', 0, "", "outside the contract"),
    ("identity", {"status": "declined", "reason": "x", "more": 1}, 0, "", "outside the contract"),
    ("identity", {"status": "ok", "result": D}, 0, "", "outside the contract"),
    ("identity", {"status": "ok", "result": [D, D]}, 0, "", "outside the contract"),
    *[("weight_manifest", {"status": "ok", "result": {"schema": schema, "algorithm": algorithm,
       "files": {"a": {"bytes": size, "sha256": D}}}}, 0, "", "outside the contract")
      for schema, algorithm, size in (("s", "sha256", True), (1, "sha256", 1), ("s", [], 1), ("t", "sha256", 1))],
    ("verify_safetensors", {"status": "ok", "result": [{"device": 1, "inode": 2}, {}, False, 0]}, 0, "",
     "outside the contract"),
])
def test_bridge_contract(tmp_path, monkeypatch, op, reply, code, mode, expected):
    _engine(tmp_path, monkeypatch, reply, code)
    monkeypatch.setenv("PQ_SHIPCARD_RS_MODE", mode)
    def run():
        return shipcard_rs.run_shipcard(shipcard_rs.shipcard_engine(), op, root=tmp_path, scopes=[[False] * 3],
                               exact={"schema": "s", "algorithm": "sha256"} if "manifest" in op else None)

    if expected == "fast":
        assert run() == [D]
    else:
        with pytest.raises(ValueError if expected.startswith("declined:") else RuntimeError, match=expected):
            run()


def test_surrogate_paths_cannot_select_another_hasher(tmp_path, monkeypatch):
    _engine(tmp_path, monkeypatch, {"status": "ok", "result": [D]})
    with pytest.raises(ValueError, match="UTF-8"):
        shipcard.compute_model_sha(tmp_path / os.fsdecode(b"\xff"))


@pytest.mark.parametrize("fault", ["pin only", "path only", "upper pin", "spaced pin", "relative", "//", "spaced path",
                                   "nul", "symlink", "not executable", "fifo", "absent", "wrong pin", "mode",
                                   "threads 0", "threads x"])
def test_configuration_fails_closed_before_any_input(tmp_path, monkeypatch, fault):
    script = _engine(tmp_path, monkeypatch, {"status": "declined", "reason": "x"})
    pin = os.environ[shipcard_rs.PIN]
    change = {"pin only": (None, pin), "path only": (str(script), None), "upper pin": (str(script), pin.upper()),
              "spaced pin": (str(script), pin + " "), "relative": ("engine", pin), "//": ("/" + str(script), pin),
              "absent": (str(tmp_path / "absent"), pin), "wrong pin": (str(script), "0" * 64),
              "spaced path": (f"{script} ", pin)}
    if fault == "symlink":
        (tmp_path / "alias").symlink_to(script)
        change[fault] = (str(tmp_path / "alias"), pin)
    elif fault == "not executable":
        script.chmod(0o644)
    elif fault == "fifo":
        os.mkfifo(tmp_path / "pipe")
        change[fault] = (str(tmp_path / "pipe"), pin)
    elif fault == "mode":
        monkeypatch.setenv("PQ_SHIPCARD_RS_MODE", "fast")
    elif fault.startswith("threads"):
        monkeypatch.setenv("PQ_SHIPCARD_RS_THREADS", fault.split()[1])
    elif fault == "nul":  # the environment cannot hold NUL, so the bridge's view of it does
        monkeypatch.setattr(shipcard_rs.os, "environ", {shipcard_rs.ENGINE: f"{script}\x00", shipcard_rs.PIN: pin})
        change[fault] = ()
    for name, value in zip((shipcard_rs.ENGINE, shipcard_rs.PIN), change.get(fault, (str(script), pin))):
        monkeypatch.delenv(name) if value is None else monkeypatch.setenv(name, value)
    absent = tmp_path / "absent"  # each entry point checks the engine before its input
    for call in (lambda: shipcard.compute_model_sha(absent), lambda: shipcard.build_weight_content_manifest(absent),
                 lambda: shipcard.verify_safetensors_content_once(absent, expected_weight_manifest=None,
                                                                  expected_tensor_sha256={})):
        with pytest.raises((RuntimeError, RustEnvError), match=shipcard_rs.ENGINE):
            call()


def test_engine_bytes_are_rehashed_on_every_call(tmp_path, monkeypatch):
    script = _engine(tmp_path, monkeypatch, {"status": "declined", "reason": "first"})
    calls = lambda: shipcard.compute_model_sha("/")
    with pytest.raises(ValueError, match="declined: first"):
        calls()
    info = script.stat()
    with open(script, "r+b") as handle:  # same inode, size and times, other bytes
        handle.write(script.read_bytes().replace(b"\\146", b"\\147", 1))
    os.utime(script, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert (script.stat().st_ino, script.stat().st_size) == (info.st_ino, info.st_size)
    with pytest.raises(RuntimeError, match="does not match"):
        calls()


def test_execute_permission_reads_effective_ids(monkeypatch):
    for name, value in (("geteuid", 1000), ("getegid", 100), ("getgroups", [200])):
        monkeypatch.setattr(shipcard_rs.os, name, lambda value=value: value)
    row = lambda mode, uid, gid: os.stat_result((stat.S_IFREG | mode, 0, 0, 1, uid, gid, 0, 0, 0, 0))
    cases = [(0o100, 1000, 1), (0o011, 1000, 100), (0o010, 2, 200), (0o001, 2, 200), (0o001, 2, 3)]
    assert [shipcard_rs._sc_may_execute(row(*case)) for case in cases] == [True, False, True, False, True]


def test_an_interrupt_at_any_line_leaks_no_descriptor_and_closes_none_twice(tmp_path, monkeypatch):
    """Raise KeyboardInterrupt at the 1st, 2nd, ... traced line of the bridge and of SealedBuffer."""
    from prismaquant import io_buffers
    _engine(tmp_path, monkeypatch, {"status": "ok", "result": [D]})
    while shipcard_rs._SC_SEALED:  # engines sealed by earlier tests: the cache is meant to live on
        shipcard_rs._SC_SEALED.popitem()[1].close()
    traced, events = {shipcard_rs.__file__, io_buffers.__file__}, []  # ("own" | "pipe" | "adopt" | "close", fd)
    real = {"open": os.open, "memfd": io_buffers._memfd_call(), "close": os.close, "fcntl": io_buffers.fcntl.fcntl,
            "pipe": os.pipe}
    monkeypatch.setattr(os, "open", lambda *a, **k: events.append(("own", fd := real["open"](*a, **k))) or fd)
    monkeypatch.setattr(io_buffers, "_memfd_call", lambda: lambda *a: events.append(("own", fd := real["memfd"](*a))) or fd)
    monkeypatch.setattr(os, "close", lambda fd: events.append(("close", fd)) or real["close"](fd))
    # subprocess.run's pipes may close outside os.close; they only mark a reused number as not ours.
    monkeypatch.setattr(os, "pipe", lambda: (ends := real["pipe"](), events.extend([("pipe", ends[0]), ("pipe", ends[1])]))[0])
    monkeypatch.setattr(io_buffers.fcntl, "fcntl", lambda fd, cmd, arg=0: (
        events.append(("own", new := real["fcntl"](fd, cmd, arg))) or new) if cmd == io_buffers.fcntl.F_DUPFD_CLOEXEC
        else real["fcntl"](fd, cmd, arg))
    # A C file that adopts a descriptor closes it itself, out of os.close's sight; os.close on it is a double close.
    file_io = io_buffers.io.FileIO
    monkeypatch.setattr(io_buffers, "io", SimpleNamespace(
        FileIO=lambda fd, mode: events.append(("adopt", fd)) or file_io(fd, mode),
        BufferedRandom=io_buffers.io.BufferedRandom, BytesIO=io_buffers.io.BytesIO))

    def audit():
        """Descriptors still held by os.close alone, and closes of a number nobody or a file held."""
        held, stray = {}, []
        for kind, fd in events:
            if kind != "close":
                held[fd] = kind
            elif held.pop(fd, None) in (None, "adopt"):
                stray.append(fd)
        return sorted(fd for fd, kind in held.items() if kind == "own"), stray, {fd for kind, fd in events if kind == "own"}

    def interrupted(target, call):
        """Run ``call`` with an interrupt at its ``target``-th traced line; where it landed, or None."""
        count, where = [0], []

        def trace(frame, event, arg):
            if frame.f_code.co_filename not in traced:
                return None
            count[0] += event == "line"
            if event == "line" and count[0] == target:
                where.append((os.path.basename(frame.f_code.co_filename), frame.f_lineno))
                raise KeyboardInterrupt
            return trace

        sys.settrace(trace)
        try:
            call()
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)
        return where[0] if where else None

    built = []

    def run():
        shipcard.compute_model_sha("/")
        built.append(io_buffers.SealedBuffer(8))
        with io_buffers.sealed_executable("pq-sweep", BytesIO(b"#!")) as program:
            program.read()

    for target in range(1, 10_000):
        events.clear()
        where = interrupted(target, run)
        while shipcard_rs._SC_SEALED:  # so each pass seals anew
            shipcard_rs._SC_SEALED.popitem()[1].close()
        while built:
            built.pop().close()
        gc.collect()  # a file dropped by an interrupt closes when collected
        leaked, twice, opened = audit()
        assert not leaked and not twice, (target, where, leaked, twice)
        for fd in opened:
            with pytest.raises(OSError) as exc:
                os.fstat(fd)
            assert exc.value.errno == errno.EBADF, (target, where, fd)
        if where is None:
            break
    assert target > 30 and len(opened) > 5, (target, opened)
    for target in range(1, 100):  # SealedBuffer.close, retried after an interrupt: closed, and no second close fails
        buffer = io_buffers.SealedBuffer(8)
        fd = buffer._fd
        events.clear()
        where = interrupted(target, buffer.close)
        buffer.close()
        buffer.close()
        assert ("close", fd) not in events and buffer._fd is None, (target, where, events)
        with pytest.raises(OSError) as exc:
            os.fstat(fd)
        assert exc.value.errno == errno.EBADF, (target, where)
        if where is None:
            break


def test_a_file_that_fails_to_adopt_leaves_the_descriptor_to_its_stack(monkeypatch):
    from prismaquant import io_buffers
    made, closed, memfd, close = [], [], io_buffers._memfd_call(), os.close
    monkeypatch.setattr(io_buffers, "_memfd_call", lambda: lambda *a: made.append(fd := memfd(*a)) or fd)
    monkeypatch.setattr(os, "close", lambda fd: closed.append(fd) or close(fd))
    monkeypatch.setattr(io_buffers, "io", SimpleNamespace(FileIO=lambda fd, mode: (_ for _ in ()).throw(MemoryError)))
    with pytest.raises(MemoryError):
        io_buffers.SealedBuffer(8)
    monkeypatch.undo()
    assert len(made) == 1 and closed == made, (made, closed)
    with pytest.raises(OSError) as exc:
        os.fstat(made[0])
    assert exc.value.errno == errno.EBADF


def test_an_interrupt_after_publication_keeps_the_cached_engine_open(tmp_path, monkeypatch):
    _engine(tmp_path, monkeypatch, {"status": "ok", "result": [D]})

    class InterruptAfterPublishing(dict):
        def setdefault(self, key, value):
            super().setdefault(key, value)
            raise KeyboardInterrupt

    monkeypatch.setattr(shipcard_rs, "_SC_SEALED", InterruptAfterPublishing())
    with pytest.raises(KeyboardInterrupt):
        shipcard_rs.shipcard_engine()
    (buffer,) = shipcard_rs._SC_SEALED.values()
    os.fstat(buffer._fd)  # still open: the stack did not close a published buffer
    assert shipcard.compute_model_sha("/") == D
    buffer.close()


def test_engine_refuses_a_fifo_container_without_blocking(tmp_path):
    os.mkfifo(tmp_path / "a.safetensors")
    with pytest.raises(ValueError, match="not a regular file"):
        shipcard.verify_safetensors_content_once(tmp_path, expected_weight_manifest=None,
                                                 expected_tensor_sha256={"w": D}, expected_files=["a.safetensors"])


def _value(rng, depth=0):
    kinds = ["int", "float", "str", "bool", "null"] + (["list", "dict"] if depth < 3 else [])
    kind = rng.choice(kinds)
    if kind == "int":
        return rng.choice([0, -1, 2**53 + 1, -(10**30), rng.randint(-10**6, 10**6)])
    if kind == "float":
        return rng.choice([struct.unpack("<d", rng.randbytes(8))[0], rng.uniform(-1e3, 1e3), 1e16, 1e-5,
                           -0.0, 5e-324, float(rng.randint(0, 9)), float("inf")])
    if kind == "str":
        return "".join(rng.choice("aZ_ \"\\\n\t\x01\x7féΩ😀/") for _ in range(rng.randint(0, 6)))
    if kind == "list":
        return [_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    if kind == "dict":
        return {f"{rng.choice('abé😀')}{i}": _value(rng, depth + 1) for i in range(rng.randint(0, 4))}
    return rng.choice([True, False, None])


def _safetensors(rng, path, clean):
    tensors, offset = {}, 0
    for i in range(rng.randint(1, 4)):
        dtype, width = rng.choice([("F32", 4), ("BF16", 2), ("U8", 1)])
        shape = [rng.randint(0, 5), rng.randint(1, 4)]
        size = shape[0] * shape[1] * width
        tensors[f"t{i}.{rng.choice('aé')}"] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    if rng.random() < 0.3:
        tensors["__metadata__"] = {"format": "pt"}
    header = json.dumps(tensors).encode()
    fault = 1 if clean else rng.random()
    if fault < 0.05:
        header = header.replace(b'"dtype"', b'"dtype": "F32", "dtype"', 1)
    elif fault < 0.1:
        header = header[:-1] + b', "n": NaN}'
    elif fault < 0.15:
        offset += 1
    path.write_bytes(struct.pack("<Q", len(header)) + header + rng.randbytes(offset))


def _tree(rng, root):
    """A random artifact; a clean one has nothing the engine declines and many doubles to print."""
    root.mkdir()
    clean = rng.random() < 0.4
    for i in range(rng.randint(clean, 3)):
        _safetensors(rng, root / f"model-{i}.safetensors", clean)
    names = ["config.json", "tokenizer.json", "README.md", "allocation-map.png", "a.pqcb", ".gitattributes",
             "w.gguf", "serve_manifest.json", "shipcard.json", "shipcard.json.tmp7", "shipcard.json.tmpab", "x.",
             ".cache/hf/a.metadata", "sub/README.md", "sub/x.safetensors", "sub/deep/é.json", ".safetensors"]
    names = [n for n in names if not clean or n.endswith((".json", ".md", ".png", ".pqcb", ".gguf", "attributes"))
             and not n.startswith("shipcard")]
    for name in rng.sample(names, rng.randint(0, len(names))):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(json.dumps(_value(rng)).encode())
    if rng.random() < 0.7:
        quant = {"q": _value(rng), "provenance": {"artifact_inventory": _value(rng)}}
        if clean:
            doubles = (struct.unpack("<d", rng.randbytes(8))[0] for _ in range(1000))
            quant["doubles"] = [x for x in doubles if math.isfinite(x)][:300]
            quant["strings"] = [_value(rng, 3) if rng.random() < 0.5 else chr(rng.randrange(0xd800)) for _ in range(50)]
        if rng.random() < 0.5:
            quant["provenance"]["weight_content_manifest"] = shipcard.build_weight_content_manifest(root) \
                if any(root.glob("*.safetensors")) else None
        text = json.dumps(quant, ensure_ascii=rng.random() < 0.5, indent=rng.choice([None, 2]))
        tail = "" if clean else rng.choice([""] * 9 + ["x"])
        (root / "quant_config.json").write_text(text + rng.choice(["", " ", "\n"]) + tail)
    if rng.random() < 0.3 and any(root.glob("*.safetensors")):
        manifest = shipcard.build_weight_content_manifest(root)
        row = next(iter(manifest["files"].values()))
        row["bytes"] = rng.choice([row["bytes"], float(row["bytes"]), row["bytes"] + 1])
        (root / shipcard.WEIGHT_CONTENT_MANIFEST_FILENAME).write_text(json.dumps(manifest))
    special = 1 if clean else rng.random()
    if special < 0.05:
        (root / "alias.json").symlink_to(root / "config.json")
    elif special < 0.1:
        os.mkfifo(root / "pipe")
    elif special < 0.15:
        (root / "d.safetensors").mkdir()


def _file_record(path):
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _model_sha(root, native, readme, figures):
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    weights = sorted(root.glob("*.safetensors")) or sorted(root.glob("*.gguf"))
    payload = {"weights": {path.name: path.stat().st_size for path in weights}}
    if (root / "config.json").exists():
        payload["config_sha"] = _file_record(root / "config.json")["sha256"]
    quant = root / "quant_config.json"
    embedded = None
    if quant.exists():
        value = json.loads(quant.read_bytes())
        provenance = value.get("provenance", {})
        provenance.pop("artifact_inventory", None)
        embedded = provenance.get("weight_content_manifest")
        payload["quant_config_sha"] = digest(value)
    sidecar = root / shipcard.WEIGHT_CONTENT_MANIFEST_FILENAME
    if sidecar.exists() and embedded is None:
        payload["weight_content_manifest"] = json.loads(sidecar.read_bytes())
    if books := {p.name: _file_record(p) for p in root.glob("*.pqcb")}:
        payload["codebooks"] = books
    if not native or quant.exists():
        excluded = shipcard._identity_excluded(readme, figures)
        aux = {p.relative_to(root).as_posix(): _file_record(p) for p in root.rglob("*")
               if p.is_file() and p.name not in excluded and p.suffix not in (".safetensors", ".pqcb")}
        if aux:
            payload["auxiliary_files"] = aux
    return digest(payload)


def _tensor_hashes(path):
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    data = raw[8 + size:]
    return {name: hashlib.sha256(data[start:end]).hexdigest() for start, end, name in
            shipcard.safetensors_header_spans(raw[8:8 + size], data_bytes=len(data), where=path.name)}


REAL = dict(zip((shipcard_rs.ENGINE, shipcard_rs.PIN), locate_engine("pq-shipcard-rs")))


def test_hidden_checkpoint_files_bind_load_snapshot_and_rust_identity(tmp_path, monkeypatch):
    import tempfile

    engine = REAL[shipcard_rs.ENGINE]
    try:
        shipcard._require_protected_path_chain(tmp_path)
    except ValueError:
        with tempfile.TemporaryDirectory(prefix="pq-lv-", dir="/tmp") as directory:
            os.chmod(directory, 0o700)
            monkeypatch.setenv("PQ_LOAD_VIEW_DIR", directory)
            return _run_hidden_checkpoint_files_parity(tmp_path, engine)
    _run_hidden_checkpoint_files_parity(tmp_path, engine)


def _run_hidden_checkpoint_files_parity(tmp_path, engine):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"regular shard")
    (root / ".shipcard.extra.safetensors").write_bytes(b"hidden shard")
    note = root / ".shipcard.note"
    note.write_text('{"revision":1}')

    def rust_reply(op, **options):
        request = {"op": op, "root": str(root), "threads": 1, "int_max_str_digits": 0, **options}
        run = subprocess.run([engine], input=json.dumps(request), text=True,
                             capture_output=True, check=True, timeout=20)
        return json.loads(run.stdout)

    def rust_result(op, **options):
        reply = rust_reply(op, **options)
        assert reply["status"] == "ok", reply
        return reply["result"]

    manifest = rust_result("weight_manifest", exact={
        "schema": shipcard.WEIGHT_CONTENT_MANIFEST_SCHEMA, "algorithm": "sha256",
    })
    assert manifest["files"][".shipcard.extra.safetensors"]["sha256"] == hashlib.sha256(b"hidden shard").hexdigest()
    weight_digest = shipcard.canonical_json_sha256(manifest, where="Rust parity")
    models = []
    for revision in (1, 2):
        note.write_text(json.dumps({"revision": revision}))
        model_digest, = rust_result("identity", scopes=[[False] * 3])
        models.append(model_digest)
        with (
            shipcard.open_verified_load_view(root) as view,
            shipcard.open_checkpoint_snapshot(root, verify_weight_content=True) as source,
        ):
            for snapshot in (view.snapshot, source):
                assert snapshot["model_sha"] == model_digest
                assert snapshot["weight_content_sha256"] == weight_digest
            assert (view.path / note.name).read_bytes() == note.read_bytes()
    assert models[0] != models[1]
    stage = root / "shipcard.json.tmpStage123"
    stage.write_text("{}")
    for reader in (shipcard.open_checkpoint_snapshot, shipcard.open_verified_load_view):
        with pytest.raises(ValueError, match="shipcard publication incomplete"), reader(root):
            pytest.fail("reader admitted a checkpoint with an incomplete publication")
    assert rust_reply("identity", scopes=[[False] * 3]) == {
        "status": "declined", "reason": f"{stage.name}: shipcard publication stage",
    }


@pytest.mark.parametrize("ext", ["safetensors", "pqcb", "gguf"])
def test_python_and_rust_refuse_nested_weight_containers(tmp_path, monkeypatch, ext):
    engine = REAL[shipcard_rs.ENGINE]
    (tmp_path / "model.safetensors").write_bytes(b"fixture weights")
    nested = tmp_path / "subdir"
    nested.mkdir()
    path = nested / f"weights.{ext}"
    path.write_bytes(b"nested fixture")
    request = json.dumps({"op": "identity", "root": str(tmp_path), "threads": 1,
                          "int_max_str_digits": 0, "scopes": [[False] * 3]}).encode()

    def rust_identity():
        result = subprocess.run([engine], input=request, capture_output=True, check=True, timeout=20)
        return json.loads(result.stdout)

    with pytest.raises(ValueError, match="nested weight container"):
        shipcard.compute_model_sha(tmp_path)
    with pytest.raises(ValueError, match="nested weight container"):
        with shipcard.open_checkpoint_snapshot(tmp_path, verify_weight_content=True):
            pytest.fail("snapshot admitted a nested weight file")
    assert rust_identity() == {"status": "declined", "reason": f"nested weight container is unsupported: subdir/{path.name}"}
    path.rename(tmp_path / path.name)
    assert rust_identity() == {"status": "ok", "result": [shipcard.compute_model_sha(tmp_path)]}


def test_engine_matches_interpreter_digit_limit_and_symlinked_roots(tmp_path, monkeypatch):
    real = tmp_path / "real"
    real.mkdir()
    (real / "quant_config.json").write_text('{"n": ' + "7" * 700 + "}")
    (tmp_path / "link").symlink_to(real)
    limit = sys.get_int_max_str_digits()
    try:
        for digits, root in ((640, real), (0, real), (0, f"{tmp_path}/link/"), (0, tmp_path / "link/inner/..")):
            sys.set_int_max_str_digits(digits)
            if not digits and root == real:
                assert shipcard.accepted_model_shas(root) == (_model_sha(real, False, False, False),) * 3
            else:
                with pytest.raises(ValueError, match="declined"):
                    shipcard.accepted_model_shas(root)
    finally:
        sys.set_int_max_str_digits(limit)


def test_engine_cli_refuses_arguments_full_stdout_wide_limits_and_trailing_slash(tmp_path):
    engine = REAL[shipcard_rs.ENGINE]
    request = lambda **kw: json.dumps({"op": "identity", "root": str(tmp_path), "threads": 1,
                                       "int_max_str_digits": 0, "scopes": [[False] * 3], **kw}).encode()
    run = lambda *args, data=None: subprocess.run([engine, *args], input=data or request(), capture_output=True)
    assert run().returncode == 0
    assert [run("--x").returncode, run(os.fsdecode(b"\xff")).returncode] == [2, 2]
    assert run(data=request(int_max_str_digits=2**70)).returncode == 2
    with open("/dev/full", "wb") as full:
        assert subprocess.run([engine], input=request(), stdout=full, stderr=subprocess.DEVNULL).returncode == 1
    assert json.loads(run(data=request(root=f"{tmp_path}/")).stdout)["status"] == "declined"


def test_randomized_differential_parity(tmp_path, monkeypatch):
    monkeypatch.setenv("PQ_SHIPCARD_RS_THREADS", "2")
    cases = int(os.environ.get("PQ_SHIPCARD_RS_CASES", "300"))
    rng, tally = random.Random(5649), Counter()
    for case in range(cases):
        root = tmp_path / f"case{case}"
        _tree(rng, root)
        paths = sorted(root.glob("*.safetensors"))
        if paths and all(p.is_file() for p in paths):
            manifest = shipcard.build_weight_content_manifest(root)
            assert manifest["files"] == {p.name: _file_record(p) for p in paths}
            tally["manifest"] += 1
            try:
                tensors = {p.name: _tensor_hashes(p) for p in paths}
            except ValueError:
                with pytest.raises(ValueError, match="declined"):
                    shipcard.verify_safetensors_content_once(
                        root, expected_weight_manifest=manifest, expected_tensor_sha256={"invalid": D})
            else:
                ledger = {k: v for row in tensors.values() for k, v in row.items()}
                receipt = shipcard.verify_safetensors_content_once(
                    root, expected_weight_manifest=manifest, expected_tensor_sha256=ledger)
                assert {k: v["tensor_sha256"] for k, v in receipt["files"].items()} == tensors
                assert receipt["content_bytes_read"] == sum(p.stat().st_size for p in paths)
                tally["verify"] += 1
        else:
            with pytest.raises(ValueError if paths else FileNotFoundError):
                shipcard.build_weight_content_manifest(root)
        try:
            identities = shipcard.accepted_model_shas(root)
        except ValueError as exc:
            assert "declined" in str(exc)
            with pytest.raises(ValueError, match="declined"):
                shipcard.compute_model_sha(root)
            continue
        assert identities == tuple(_model_sha(root, False, *flags) for flags in [(0, 0), (1, 0), (0, 1)])
        tally["accepted"] += 1
        for native in (False, True):
            for readme in (False, True):
                for figures in (False, True):
                    assert shipcard.compute_model_sha(
                        root, legacy_native_scope=native, legacy_readme_hashed=readme,
                        legacy_figures_hashed=figures) == _model_sha(root, native, readme, figures)
                    tally["model_sha"] += 1
    assert all(tally[op] > cases // 10 for op in ("model_sha", "accepted", "manifest", "verify"))
