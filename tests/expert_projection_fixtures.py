"""Whole expert tensors and synthetic per-unit prices for CPU tests."""
import json
from types import SimpleNamespace

import pytest

from prismaquant import expert_projection as projection
from prismaquant.digests import bytes_sha256digest, bytes_sha256hex

STACK = "model.layers.2.feed_forward.experts"
SHARD = "model.safetensors"
DENSE = "model.layers.2.mlp.down_proj"
BASE_FMT = FMT = "PQ_FP8_R1024"
UP_FMT = "PQ_FP8_R1088"
WRITER_STACK = "model.layers.2.mlp.experts"
STACK_TENSORS = {
    f"{WRITER_STACK}.0.{role}.weight": shape
    for role, shape in (("w1", (16, 32)), ("w3", (16, 32)), ("w2", (32, 16)))
}


def _declared(experts=(0, 1), *, stacks=(STACK,), n=8, k=4):
    return {
        stack: {
            f"{stack}.{expert}.{role}": shape
            for expert in experts
            for role, shape in (("w1", (n, k)), ("w3", (n, k)), ("w2", (k, n)))
        }
        for stack in stacks
    }


def _projection(experts=(0, 1), *, stacks=(STACK,), n=8, k=4):
    tensors, entries = {}, {}
    roles = (("w1", "gate_proj", "w13", n, k), ("w3", "up_proj", "w13", n, k),
             ("w2", "down_proj", "w2", k, n))
    for stack in stacks:
        units = []
        for expert in experts:
            for role, leaf, group, rows, cols in roles:
                tensor = f"{stack}.{expert}.{role}.weight"
                units.append({
                    "tensor": tensor, "source_tensor": tensor, "source_layout": "unpacked_per_expert",
                    "source_slice": {"expert": expert, "selector": "whole", "transpose": False},
                    "expert": expert, "projection": leaf, "group": group, "rows": rows, "cols": cols,
                })
                tensors[tensor] = SHARD
        entries[stack] = dict(source_layout="unpacked_per_expert", experts=len(experts), units=units)
    return {
        "schema": "prismaquant.source_expert_projection.v1", "stacks": entries,
        "source": {"config_sha256": "c" * 64, "auxiliary_sha256": {},
                   "files": {SHARD: "f" * 64}, "tensors": tensors},
    }


def _carried(experts=(0, 1), *, stacks=(STACK,), n=64, k=64):
    raw = _projection(experts, stacks=stacks, n=n, k=k)
    declared = _declared(experts, stacks=stacks, n=n, k=k)
    bound = projection.bind_expert_projection(raw, declared=declared)
    return projection.carried_projection(raw, bound)


def require_projection_producer(monkeypatch):
    """Check a local round trip without an external producer or a subprocess."""
    carried = _carried(n=8, k=4)
    source, units, stacks = projection.carried_units(carried)
    assert source == _projection()["source"]
    assert stacks == dict.fromkeys(_declared()[STACK], STACK)
    assert {name: (row["rows"], row["cols"]) for name, row in units.items()} == _declared()[STACK]
    return carried


def _units():
    return list(_declared()[STACK])


def _stack_surface():
    return _carried((0,), stacks=(WRITER_STACK,), n=16, k=32)


def _context(surface):
    _, units, stack_of = projection.carried_units(surface)
    shapes = {unit["tensor"]: (unit["rows"], unit["cols"]) for unit in units.values()}
    members, layouts = {}, {}
    for name, unit in units.items():
        stack = stack_of[name]
        members.setdefault(stack, []).append(unit["tensor"])
        layouts[stack] = unit["source_layout"]
    return shapes, members, layouts


def _blob(name, fmt=FMT):
    """Use a fixed 128-byte input for the two-expert price fixture."""
    return bytes_sha256digest(f"{name}:{fmt}".encode()) * 4


def _receipt(name, unit, fmt=FMT, *, blob=None):
    if blob is None:
        blob = _blob(name, fmt)
    return {"file": name.replace(".", "__") + f"__{fmt}.bin",
            "blob_sha256": bytes_sha256hex(blob), "blob_bytes": len(blob),
            "identity": {"unit": name, "format": fmt, "projection": dict(unit)}}


def _record(tmp_path, name, unit, *, q256=1024):
    fmt = f"PQ_FP8_R{q256}"
    blob = bytes_sha256digest(name.encode()) * 3
    record = _receipt(name, unit, fmt, blob=blob)
    (tmp_path / record["file"]).write_bytes(blob)
    return record


def _world(tmp_path):
    """One dense unit and a complete expert with independently priced rows."""
    carried = _carried((0,), n=8, k=4)
    _, experts, _ = projection.carried_units(carried)
    shapes = {DENSE: [2, 2], **{name: list(shape) for name, shape in _declared((0,))[STACK].items()}}
    names = sorted(shapes)
    records = {name: _record(tmp_path, name, experts.get(name, {})) for name in names}
    rows = {name: {FMT: dict(predicted_dloss=1e-3, wire_bytes=records[name]["blob_bytes"]),
                   UP_FMT: dict(predicted_dloss=5e-4, wire_bytes=len(_blob(name, UP_FMT)))}
            for name in names}
    cost = {"costs": rows, "provenance": {projection.PROJECTION_KEY: carried}}
    roster = {"units": {name: {"weight": {"shape": shape}} for name, shape in shapes.items()}}
    return names, experts, records, cost, roster, shapes


@pytest.fixture
def case(tmp_path):
    """Write a real checkpoint and compare the six live tensors to the mapped source."""
    import torch
    from safetensors.torch import save_file

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "lfm2_moe", "architectures": ["Lfm2MoeForCausalLM"], "num_experts": 2,
    }))
    declared = _declared(n=64, k=64)
    generator = torch.Generator().manual_seed(183)
    weights = {name: torch.randn(shape, generator=generator, dtype=torch.bfloat16)
               for name, shape in declared[STACK].items()}
    save_file({name + ".weight": value for name, value in weights.items()}, str(model / SHARD))
    population = SimpleNamespace(declared=declared)
    carried, units = projection.project_capture_experts(population, weights=weights, model_path=model)
    assert units == _carried()["stacks"][STACK]
    assert carried["producer"]["source"]["tensors"] == dict.fromkeys(
        (name + ".weight" for name in _units()), SHARD)
    return SimpleNamespace(model=model, weights=weights, units=units, carried=carried, population=population)
