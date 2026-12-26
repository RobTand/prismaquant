#!/usr/bin/env python3
"""Diff one file between two row-0055 arms.

    diff_entry.py --a NAME=DIR --b NAME=DIR FILE [FILE ...]

``FILE`` is a path relative to each arm directory, such as
``cache/<unit>__PQ_FP4_R896.pt``. The file is decoded (pickle, JSON,
``torch.load`` or safetensors), each arm's own directory is replaced by
``<arm>`` in every string, and every differing dotted field is printed with
both values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

VOLATILE = {"seconds", "encode_seconds", "wall_seconds", "memory_guard", "baseline",
            "anchor_batch_growth_bytes"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode(path: Path):
    if path.suffix == ".json":
        return json.loads(path.read_text())
    if path.suffix == ".pkl":
        with open(path, "rb") as handle:
            return pickle.load(handle)
    if path.suffix == ".pt":
        import torch
        return torch.load(path, map_location="cpu", weights_only=False)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    raise ValueError(f"unsupported file type: {path}")


def substitute(value, arm: Path):
    if isinstance(value, str):
        return value.replace(str(arm), "<arm>")
    if isinstance(value, dict):
        return {substitute(k, arm): substitute(v, arm) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(substitute(v, arm) for v in value)
    return value


def differences(a, b, path=()):
    """Every dotted path at which ``a`` and ``b`` differ."""
    try:
        import torch
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            same = (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                    and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b))
            return [] if same else [path]
    except ImportError:
        pass
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b), key=str):
            if key not in a or key not in b:
                out.append(path + (key,))
            else:
                out.extend(differences(a[key], b[key], path + (key,)))
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [path]
        out = []
        for index, (x, y) in enumerate(zip(a, b)):
            out.extend(differences(x, y, path + (index,)))
        return out
    if hasattr(a, "__dict__") and type(a) is type(b):
        return differences(vars(a), vars(b), path)
    return [] if a == b else [path]


def volatile(path) -> bool:
    if any(part in VOLATILE for part in path):
        return True
    # cost.pkl names the execution record by path and digest; its content is
    # compared as its own file.
    return len(path) >= 2 and path[-2] == "capture_load_execution" and path[-1] in ("path", "sha256")


def unwrap(value):
    """Decode nested pickled payloads so the diff reports their fields.

    A checkpoint unit shard is an envelope whose ``payload`` is the unit state
    pickled on its own, beside that pickle's digest
    (``cost_stage_checkpoint.write_unit``). Comparing the bytes reports the
    whole payload as one opaque difference, so unpickle anything that carries
    a pickle protocol header and recurse.
    """
    if isinstance(value, bytes):
        if value[:1] != b"\x80":
            return value
        try:
            return unwrap(pickle.loads(value))
        except Exception:  # noqa: BLE001 - not a pickle after all
            return value
    if isinstance(value, dict):
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(unwrap(item) for item in value)
    return value


def displayed_value(value, path):
    """Render a known difference, distinguishing an absent key from its value."""
    for part in path:
        if isinstance(value, dict) and part not in value:
            return "<missing>"
        value = value[part]
    return repr(value)[:300]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="NAME=DIR")
    parser.add_argument("--b", required=True, help="NAME=DIR")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    (name_a, arm_a), (name_b, arm_b) = (
        (item.split("=", 1)[0], Path(item.split("=", 1)[1]).resolve())
        for item in (args.a, args.b))
    worst = 0
    for name in args.files:
        pa, pb = arm_a / name, arm_b / name
        same = sha256(pa) == sha256(pb)
        print(f"{name}\n  sha256 equal: {same}")
        if same:
            continue
        da = substitute(unwrap(decode(pa)), arm_a)
        db = substitute(unwrap(decode(pb)), arm_b)
        paths = differences(da, db)
        print(f"  differing fields: {len(paths)}")
        for path in paths:
            dotted = ".".join(map(str, path)) or "<root>"
            print(f"    {dotted}\n      {name_a}: {displayed_value(da, path)}"
                  f"\n      {name_b}: {displayed_value(db, path)}"
                  f"\n      volatile: {volatile(path)}")
        if isinstance(da, dict):
            print(f"  keys: {sorted(map(str, da))}")
        worst = max(worst, len(paths))
    return 0 if worst == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
