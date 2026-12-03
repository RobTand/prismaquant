"""The optional shipcard engine (PQ #5649): bridge contract and differential parity.

The contract tests run everywhere. The differential test runs only where
``PQ_SHIPCARD_RS`` names a built engine (the crate's Flux check job): it
builds random artifact trees and requires every public result and every
refusal to be identical with the engine on and off.
"""
from __future__ import annotations

import json
import math
import os
import random
import struct
import subprocess
from collections import Counter

import pytest

from prismaquant import shipcard, shipcard_rs


def _engine(tmp_path, reply, code=0):
    script = tmp_path / "engine"
    text = reply if isinstance(reply, str) else json.dumps(reply)
    script.write_text(f"#!/bin/sh\ncat >/dev/null\nprintf '%s' '{text}'\nexit {code}\n")
    script.chmod(0o755)
    return str(script)


def test_unset_engine_runs_reference(monkeypatch):
    monkeypatch.delenv(shipcard_rs.ENGINE, raising=False)
    assert shipcard_rs.native_or_reference("identity", lambda: "ref", root="/x") == "ref"


@pytest.mark.parametrize("reply,code,mode,expected", [
    ({"status": "declined", "reason": "symlink"}, 0, "", "ref"),
    ({"status": "ok", "result": "ref"}, 0, "compare", "ref"),
    ({"status": "ok", "result": "fast"}, 0, "", "fast"),
    ({"status": "ok", "result": "fast"}, 0, "compare", "differs from the Python reference"),
    ({"status": "ok"}, 0, "", "malformed reply"),
    ({}, 2, "", "exited 2"),
    ("not json", 0, "", "failed"),
    ([], 0, "", "malformed reply"),
])
def test_bridge_contract(tmp_path, monkeypatch, reply, code, mode, expected):
    monkeypatch.setenv(shipcard_rs.ENGINE, _engine(tmp_path, reply, code))
    monkeypatch.setenv("PQ_SHIPCARD_RS_MODE", mode)
    if expected in ("ref", "fast"):
        assert shipcard_rs.native_or_reference("identity", lambda: "ref", root=tmp_path) == expected
    else:
        with pytest.raises(RuntimeError, match=expected):
            shipcard_rs.native_or_reference("identity", lambda: "ref", root=tmp_path)


def test_missing_engine_is_a_fault_not_a_refusal(tmp_path, monkeypatch):
    monkeypatch.setenv(shipcard_rs.ENGINE, str(tmp_path / "absent"))
    with pytest.raises(RuntimeError, match="failed: FileNotFoundError"):
        shipcard_rs.native_or_reference("identity", lambda: "ref", root=tmp_path)


def test_compare_mode_refuses_engine_accepting_a_reference_refusal(tmp_path, monkeypatch):
    monkeypatch.setenv(shipcard_rs.ENGINE, _engine(tmp_path, {"status": "ok", "result": "x"}))
    monkeypatch.setenv("PQ_SHIPCARD_RS_MODE", "compare")
    with pytest.raises(RuntimeError, match="accepted input the Python reference refuses"):
        shipcard_rs.native_or_reference("identity", lambda: 1 / 0, root=tmp_path)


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


def _outcome(call):
    try:
        return "ok", json.dumps(call())  # exact: key order, and 1 is not 1.0 or True
    except Exception as exc:  # noqa: BLE001 - the refusal itself is under comparison
        return "raise", type(exc).__name__, str(exc)


def _calls(root):
    calls = {f"model_sha{flags}": lambda f=flags: shipcard.compute_model_sha(
        root, legacy_native_scope=f[0], legacy_readme_hashed=f[1], legacy_figures_hashed=f[2])
        for flags in [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]}
    calls["accepted"] = lambda: shipcard.accepted_model_shas(root)
    calls["manifest"] = lambda: shipcard.build_weight_content_manifest(root)
    names = sorted(p.name for p in root.glob("*.safetensors"))
    ledger = {}
    for name in names:
        fd = os.open(root / name, os.O_RDONLY | os.O_NONBLOCK)
        try:
            ledger |= shipcard._verify_open_safetensors_fd(fd, name=name, initial_stat=os.fstat(fd))[0]["tensor_sha256"]
        except Exception:  # noqa: BLE001 - a corrupt container is still compared
            pass
        finally:
            os.close(fd)
    ledger = ledger or {"absent": "0" * 64}
    calls["verify"] = lambda: shipcard.verify_safetensors_content_once(
        root, expected_weight_manifest=None, expected_tensor_sha256=ledger, expected_files=names or ["none"])
    return calls


@pytest.mark.skipif(not os.environ.get(shipcard_rs.ENGINE), reason="needs a built pq-shipcard-rs")
def test_randomized_differential_parity(tmp_path, monkeypatch):
    engine, run, replies = os.environ[shipcard_rs.ENGINE], subprocess.run, []

    def recording_run(*args, **kwargs):
        child = run(*args, **kwargs)
        replies.append(json.loads(child.stdout)["status"] if child.returncode == 0 else "fault")
        return child

    monkeypatch.delenv("PQ_SHIPCARD_RS_MODE", raising=False)
    monkeypatch.setattr(shipcard_rs.subprocess, "run", recording_run)
    cases = int(os.environ.get("PQ_SHIPCARD_RS_CASES", "300"))
    rng, tally = random.Random(5649), Counter()
    for case in range(cases):
        root = tmp_path / f"case{case}"
        monkeypatch.delenv(shipcard_rs.ENGINE)
        _tree(rng, root)
        reference = {name: _outcome(call) for name, call in _calls(root).items()}
        monkeypatch.setenv(shipcard_rs.ENGINE, engine)
        for name, call in _calls(root).items():
            replies.clear()
            assert _outcome(call) == reference[name], (case, name)
            served = replies[-1] if replies else "not reached"
            answer = "" if served == "ok" else ", reference " + ("refused" if reference[name][0] == "raise" else "answered")
            tally[name.split("(")[0], served + answer] += 1
    print(f"pq-shipcard-rs parity over {cases} trees, {sum(tally.values())} equal comparisons:")
    for (op, outcome), count in sorted(tally.items()):
        print(f"  {op}: {outcome}: {count}")
    assert all(tally[op, "ok"] > cases // 10 for op in ("model_sha", "accepted", "manifest", "verify"))
