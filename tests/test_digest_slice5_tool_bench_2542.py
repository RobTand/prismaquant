"""Slice 5 of #1301 (#2542): tool bench digest calls use their byte-identical digests owners."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from prismaquant import digests
from tools import duplication_inventory as inventory
from tools import exl3_grouped_down_replay as exl3
from tools.benchmarks import joint_validation_pair as pair

ROOT = Path(__file__).resolve().parents[1]
# Stems, not paths: a literal path would make each tool a library edge of this test.
MIGRATED = ("bench_fence_rehash", "benchmarks/joint_validation_pair", "chain_roll_bench",
            "exl3_grouped_down_replay", "joint_prepare_startup_probe", "render_window_bench",
            "staged_exact_read_bench", "staged_read_stream_ab", "unit_journal_bench")
# Each profile and the json.dumps keywords of the calls it replaced.
ORIGINAL_KWARGS = {
    "DIRECT_ASCII_INDENT1_LAX": {"indent": 1, "sort_keys": True},
    "DIRECT_ASCII_INDENT2_STRICT": {"sort_keys": True, "indent": 2, "allow_nan": False},
}
VALUES = {
    "nested-unicode": {"b": [1, {"z": None, "a": "café ☃ \U0001F600"}], "a": {"y": True, "x": 1.5}},
    "empty": [{}, [], ""],
    "surrogate": {"s": "\ud800"},
    "nonfinite": {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")},
    "mixed-keys": {1: "x", "a": 2},
    "big-int": {"n": 1 << 70, "f": -0.0},
}
SIZES = (0, 1, (1 << 20) - 1, 1 << 20, (1 << 20) + 1, (5 << 19) + 7)


def _outcome(encode, value):
    try:
        return encode(value)
    except (TypeError, ValueError) as error:
        return type(error), str(error)


def _consumer(stem, *names, **owners):
    """Run a tool's own function bodies without importing the tool.

    Importing chain_roll_bench or bench_fence_rehash would pull their lazy
    prismaquant imports into this test's reach. The names are those the tool
    imports from digests.
    """
    tree = ast.parse((ROOT / f"tools/{stem}.py").read_text(encoding="utf-8"))
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"Path": Path, "json": json, "os": os, "time": time, **owners}
    exec(compile(ast.Module(body, []), stem, "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


chain = _consumer("chain_roll_bench", "_sha256_file", "load_verified_json",
                  file_sha256hex=digests.file_sha256hex, bytes_sha256hex=digests.bytes_sha256hex)
fence = _consumer("bench_fence_rehash", "_write_drifted_wires", IncrementalSha256=digests.IncrementalSha256)


def _payload(size):
    return bytes((index * 131 + size) % 251 for index in range(size))


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("profile", ORIGINAL_KWARGS)
def test_profile_matches_the_replaced_json_dumps(profile, value):
    want = _outcome(lambda v: json.dumps(v, **ORIGINAL_KWARGS[profile]), VALUES[value])
    assert _outcome(getattr(digests, profile).text, VALUES[value]) == want


def test_the_parity_cases_exercise_each_option():
    assert digests.DIRECT_ASCII_INDENT1_LAX.text(VALUES["nonfinite"]) == (
        '{\n "-inf": -Infinity,\n "inf": Infinity,\n "nan": NaN\n}')
    with pytest.raises(ValueError, match="Out of range float values"):
        digests.DIRECT_ASCII_INDENT2_STRICT.text(VALUES["nonfinite"])
    with pytest.raises(TypeError, match="not supported between instances"):
        digests.DIRECT_ASCII_INDENT1_LAX.text(VALUES["mixed-keys"])
    assert digests.DIRECT_ASCII_INDENT2_STRICT.text({"s": "\ud800é"}) == '{\n  "s": "\\ud800\\u00e9"\n}'
    assert not digests.DIRECT_ASCII_INDENT1_LAX.text({"a": 1}).endswith("\n")


@pytest.mark.parametrize("size", SIZES)
def test_byte_and_incremental_owners_match_hashlib(size):
    data = _payload(size)
    want = hashlib.sha256(data).hexdigest()
    assert digests.bytes_sha256hex(data) == digests.bytes_sha256hex(bytearray(data)) == want
    assert digests.bytes_sha256hex(memoryview(data)) == want
    incremental = digests.IncrementalSha256()
    for start in range(0, size, 4093):
        incremental.update(memoryview(data)[start:start + 4093])
    assert incremental.hexdigest() == want


@pytest.mark.parametrize("size", SIZES)
def test_file_owners_match_the_replaced_reads(tmp_path, monkeypatch, size):
    path = tmp_path / "blob.bin"
    path.write_bytes(_payload(size))
    legacy = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            legacy.update(block)
    reads = []

    class Spy:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def read(self, count):
            reads.append(count)
            return self.handle.read(count)

    monkeypatch.setitem(vars(digests), "open", lambda p, mode: Spy(open(p, mode)))
    assert chain._sha256_file(path) == legacy.hexdigest()
    assert set(reads) == {1 << 20} and len(reads) == -(-size // (1 << 20)) + 1
    with path.open("rb") as stream:
        want = hashlib.file_digest(stream, "sha256").hexdigest()
    assert pair.sha(path) == want == legacy.hexdigest()
    with path.open("rb") as stream:
        stream.read(min(size, 3))
        assert digests.file_digest_sha256hex(stream) == hashlib.sha256(_payload(size)[3:]).hexdigest()


def test_pair_sha_keeps_its_missing_path_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        pair.sha(tmp_path / "absent")


def test_verified_json_keeps_its_bytes_and_refusal(tmp_path):
    path = tmp_path / "slice.json"
    path.write_bytes(b'{"caf\xc3\xa9": [1, 2]}\n')
    good = hashlib.sha256(path.read_bytes()).hexdigest()
    assert chain.load_verified_json(path, good) == {"café": [1, 2]}
    with pytest.raises(SystemExit, match=f"sha256 {good} is not {'0' * 64}"):
        chain.load_verified_json(path, "0" * 64)


def test_drifted_wires_record_the_hashlib_digest_of_their_bytes(tmp_path):
    wires = fence._write_drifted_wires(tmp_path, 2, 2)
    assert len({digest for _, _, digest in wires}) == 2
    for path, recorded, digest in wires:
        raw = path.read_bytes()
        assert (recorded["bytes"], digest) == (2 << 20, hashlib.sha256(raw).hexdigest())


@pytest.mark.parametrize("value", VALUES)
def test_replay_result_json_keeps_its_bytes(value):
    replaced = _outcome(lambda v: json.dumps(v, sort_keys=True, indent=2, allow_nan=False), VALUES[value])
    assert _outcome(exl3.result_json, VALUES[value]) == replaced


def test_migrated_tools_keep_only_the_retained_raw_benchmarks():
    sites = set()
    for stem in MIGRATED:
        rel = f"tools/{stem}.py"
        sites |= inventory._digest_sites(rel, ast.parse((ROOT / rel).read_text(encoding="utf-8")))
    # The two raw benchmarks of bench_fence_rehash stay under #2543.
    assert sites == {f"hashlib:tools/{MIGRATED[0]}.py::{scope}" for scope in ("_busy_consumer", "_read_digest")}


@pytest.mark.parametrize("stem", [stem for stem in MIGRATED if stem != "exl3_grouped_down_replay"])
def test_each_entry_point_still_starts_without_a_python_path(tmp_path, stem):
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    run = subprocess.run([sys.executable, "-I", str(ROOT / f"tools/{stem}.py"), "--help"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert (run.returncode, run.stderr) == (0, "")
    assert "usage:" in run.stdout
