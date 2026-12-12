"""Read PACT plan inputs without changing their on-disk identity."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from itertools import groupby
from math import prod
import re
from typing import Any, Literal

from .activation_operators import candidate_format, grid_family
from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_roles import (
    PROJECTIONS, embedding_owner, module_role_formats, optional_component, require_distinct_block_owners,
)

_check = Contract()
_Doc = Mapping[str, Any]
_Shape = tuple[int, int]
_Kind = Literal["body", "lm_head", "embed_tokens", "mtp", "passthrough"]


@dataclass(frozen=True, slots=True)
class NumericClass:
    device_arch: str
    dtype_contract: str
    grouped_backend: str
    image_digest: str

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            _check.string(value, where=name)

    def to_dict(self) -> dict[str, str]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> NumericClass:
        keys = frozenset(f.name for f in fields(cls))
        doc = _check.exact_mapping(value, keys=keys, where="numeric_class")
        return cls(**{key: _check.string(doc[key], where=key) for key in keys})


def check_numeric_class_compat(expected: NumericClass, observed: NumericClass) -> None:
    if not isinstance(expected, NumericClass) or not isinstance(observed, NumericClass):
        raise ValueError("expected and observed must both be NumericClass")
    for name, value in expected.to_dict().items():
        actual = getattr(observed, name)
        if value != actual:
            raise ValueError(f"numeric_class.{name} mismatch, expected {value!r}, observed {actual!r}")


@dataclass(frozen=True, slots=True)
class DeployedUnit:
    """One logical assignment member. A fused frame can own several members."""

    name: str
    tensor: str
    module: str
    kind: _Kind
    format: str | None
    shape: _Shape | None
    rank_shape: _Shape | None
    layer: int | None
    expert: int | None


@dataclass(frozen=True, slots=True)
class DispatchedOp:
    module: str
    runtime_module: str
    members: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RankStorage:
    tp_rank: int
    ep_rank: int
    replicated: tuple[str, ...]
    sharded: tuple[str, ...]
    resident_bytes: int


@dataclass(frozen=True, slots=True)
class _Frame:
    runtime: str
    units: tuple[DeployedUnit, ...]
    experts: int
    resident: tuple[int, ...]


def _shape(dims: Sequence[int], name: str) -> _Shape:
    rows, cols = dims
    return (_check.integer(rows, where=f"{name} rows", minimum=1),
            _check.integer(cols, where=f"{name} cols", minimum=1))


def _layer(name: str) -> int | None:
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(match[1]) if match else None


def _body_members(plan: _Doc, profile: _Doc | None, topology: _Doc | None) -> dict[str, tuple[str, ...]]:
    if topology is not None:
        if "topology_sha256" in plan and plan["topology_sha256"] != codec.sha256(topology):
            raise ValueError("topology differs from plan_inputs")
        blocks = topology["blocks"]
        grouped = {b["module"]: tuple(b["members"]) for b in blocks}
        if len(grouped) != len(blocks) or grouped.keys() & plan["fixed_members"].keys():
            raise ValueError("duplicate topology module")
        return grouped | {m: tuple(names) for m, names in plan["fixed_members"].items()}

    from .model_profiles.structure import ModelStructureSpec, load_structure_spec

    spec = (ModelStructureSpec.from_dict(profile) if profile is not None
            else load_structure_spec(plan["profile"]) if "profile" in plan else None)
    grouped = {}
    for module in plan["producer_modules"]:
        members = (module,)
        if spec and module not in plan["source_keys"]:
            for group in spec.fused_groups:
                if module.endswith("." + group.target_suffix):
                    prefix = module.removesuffix(group.target_suffix)
                    members = tuple(prefix + suffix for suffix in group.member_suffixes)
                    break
        grouped[module] = members
    for module, stack in plan["stacks"].items():
        count = _check.integer(stack["experts"], where=module, minimum=1)
        grouped[module] = tuple(f"{module}.{i}.{role}" for i in range(count) for role in PROJECTIONS)
    return grouped


def _manifest_roles(info: _Doc, tensors: dict[str, str]) -> tuple[dict[str, str], dict[str, _Shape]]:
    shapes: dict[str, _Shape] = {}
    for tensor, parts in groupby(info["roles"], key=lambda r: r["tensor"]):
        if tensor not in tensors or tensors[tensor] in shapes:
            raise ValueError(f"unknown or interleaved manifest tensor {tensor}")
        rows = 0
        columns = set()
        for role in parts:
            n, k = _shape((role["rows"], role["cols"]), tensor)
            if role.get("row_offset", 0) != rows or role.get("padding_rows", 0):
                raise ValueError(f"invalid manifest slice at {tensor}")
            columns.add(k)
            rows += n
        if len(columns) != 1 or role.get("source_rows", rows) != rows:
            raise ValueError(f"incomplete manifest tensor {tensor}")
        shapes[tensors[tensor]] = rows, k
    if tuple(shapes) != tuple(tensors.values()):
        raise ValueError("manifest members differ from the plan")
    formats, _ = module_role_formats(info, tensors)
    return formats, shapes


def _frames(plan: _Doc, profile: _Doc | None, manifest: _Doc | None, topology: _Doc | None,
            header: _Doc, prices: Mapping[str, Sequence[int]]) -> tuple[_Frame, ...]:
    members = _body_members(plan, profile, topology)
    native = dict(plan["producer_modules"])
    native.update({m: s["source"] for m, s in plan["stacks"].items()})
    runtime = dict(plan["runtime_modules"])
    if not members or members.keys() != runtime.keys() or members.keys() != native.keys():
        raise ValueError("body owners differ from plan")
    sources = dict(plan["source_keys"])
    experts = dict(plan["expert_units"])
    stacks = dict(plan["stacks"])
    head = plan.get("output_head_tensor", sources.get("lm_head"))
    for m, names in members.items():
        if head and any(sources.get(n) == head for n in names):
            native[m] = runtime[m]
    fixed = {}
    for module, names in plan["fixed_members"].items():
        if members.get(module) != tuple(names):
            raise ValueError(f"wrong fixed members for {module}")
        key = native[module] if module in stacks else sources[names[0]]
        entry = plan["fixed_entries"][key]
        fixed[module] = candidate_format(f"{grid_family(entry['grid'])}_R{entry['q256']}", entry.get("activation_contract"))

    embedding = plan.get("embedding")
    mtp = plan.get("mtp_plan", {})
    if "embedding" in plan:
        owner = embedding_owner(embedding["tensor"])
        if owner != embedding["owner"] or owner in members:
            raise ValueError("invalid embedding owner")
        members[owner] = (owner,)
        sources[owner] = embedding["tensor"]
        native[owner], runtime[owner] = owner, embedding["runtime_module"]
        fixed[owner] = _check.string(embedding["format"], where="embedding format")
    if "mtp_plan" in plan:
        draft = mtp["formats"]
        if (not draft or draft.keys() != mtp["members"].keys() or draft.keys() != mtp["runtime_modules"].keys()
                or draft.keys() & members.keys()):
            raise ValueError("incomplete or overlapping MTP roster")
        members.update({m: tuple(names) for m, names in mtp["members"].items()})
        sources.update(mtp["source_keys"])
        experts.update(mtp["expert_units"])
        stacks.update(mtp.get("stacks", {}))
        native.update({m: m for m in draft})
        runtime.update(mtp["runtime_modules"])
        fixed.update({m: _check.string(fmt, where=m) for m, fmt in draft.items()})

    require_distinct_block_owners({m: (native[m], runtime[m]) for m in members})
    sources.update({n: row["tensor"] for n, row in experts.items()})
    names_all = [n for names in members.values() for n in names]
    if (set(names_all) != sources.keys() or len(names_all) != len(sources)
            or len(set(sources.values())) != len(sources)):
        raise ValueError("unit roster differs from plan sources")
    if manifest is not None and ("export_partition" in manifest or set(native.values()) != manifest["modules"].keys()):
        raise ValueError("incomplete or unexpected manifest modules")
    if not prices.keys() <= members.keys():
        raise ValueError("unknown resident price owner")

    frames = []
    for m, names in members.items():
        if not names:
            raise ValueError(f"empty module {m}")
        info = manifest["modules"][native[m]] if manifest is not None else None
        formats: dict[str, str] = {}
        shapes: dict[str, _Shape] = {}
        if info is not None:
            formats, shapes = _manifest_roles(info, {sources[n]: n for n in names})
        count = _check.integer(stacks[m]["experts"], where=m, minimum=1) if m in stacks else 0
        if count and len(names) != len(PROJECTIONS) * count:
            raise ValueError(f"incomplete routed stack {m}")
        units = []
        for i, name in enumerate(names):
            tensor = sources[name]
            kind: _Kind = ("mtp" if m in mtp.get("formats", {}) else "embed_tokens" if embedding and m == embedding["owner"]
                           else "lm_head" if tensor == head else "body")
            expert = None
            shape = shapes.get(name)
            if count:
                row = experts[name]
                expert = _check.integer(row["expert"], where=name, minimum=0)
                if (expert, row["projection"]) != (i // 3, PROJECTIONS[i % 3]):
                    raise ValueError(f"wrong expert ownership at {name}")
                dims = (row["rows"], row["cols"])
            elif kind == "embed_tokens":
                dims = embedding["shape"]
            else:
                dims = header.get(tensor, {}).get("shape")
            if dims is not None:
                declared = _shape(dims, name)
                if shape and declared != shape:
                    raise ValueError(f"manifest shape differs at {name}")
                shape = declared
            local = plan.get("rank_shapes", {}).get(name)
            fmt = formats.get(name, fixed.get(m))
            if m in fixed and fmt != fixed[m]:
                raise ValueError(f"wrong fixed format for {m}")
            units.append(DeployedUnit(name, tensor, m, kind, fmt, shape,
                                      _shape(local, name) if local else None, _layer(m), expert))
        rates = prices.get(m)
        if kind == "embed_tokens":
            rates = embedding["resident_bytes_by_rank"]
            if info and info.get("resident_bytes_by_rank", rates) != rates:
                raise ValueError("embedding rank bytes differ from plan")
        elif rates is None and info and "resident_bytes_resident_mode" in info:
            rates = (info["resident_bytes_resident_mode"],)
        resident = tuple(_check.integer(n, where=f"{m} resident bytes", minimum=0 if kind == "embed_tokens" else 1)
                         for n in rates or ())
        frames.append(_Frame(runtime[m], tuple(units), count, resident))
    return tuple(frames)


def _tp_sharded(unit: DeployedUnit, tp: int) -> bool:
    if unit.kind == "embed_tokens":
        return tp > 1
    if tp == 1:
        return False
    if unit.shape is None or unit.rank_shape is None:
        raise ValueError(f"missing TP geometry for {unit.name}")
    rows, cols = unit.rank_shape
    if unit.shape == (rows * tp, cols):
        return True
    if unit.kind != "lm_head":
        if unit.shape == (rows, cols * tp):
            return True
        if unit.shape == unit.rank_shape:
            return False
    raise ValueError(f"{unit.name} has no divisible TP{tp} axis for rank shape {unit.rank_shape}")


@dataclass(frozen=True, slots=True, init=False)
class PlanView:
    """Snapshot the pinned plan. All inputs remain caller-owned.

    Pass the checkpoint header before export or the Tessera manifest after export.
    For sharded frames supply exact module prices in EP-major, TP-minor order.
    The optional reverse workspace maps decoder indices to graph and scratch bytes.
    Use the next index for the head. Include the prelude and pending writes in each peak.
    """

    plan_inputs_sha256: str
    tensor_parallel: int
    _frames: tuple[_Frame, ...]
    _fixed: tuple[tuple[str, int], ...]
    _passthrough: tuple[DeployedUnit, ...]
    _workspace: tuple[tuple[int, int], ...]

    def __init__(self, plan_inputs: _Doc, profile: _Doc | None = None, manifest: _Doc | None = None, *,
                 topology: _Doc | None = None, header: _Doc | None = None,
                 resident_by_rank: Mapping[str, Sequence[int]] | None = None,
                 reverse_workspace: Mapping[int, int] | None = None) -> None:
        plan = plan_inputs
        tp = _check.integer(plan["tensor_parallel"], where="tensor_parallel", minimum=1)
        frames = _frames(plan, profile, manifest, topology, header or {}, resident_by_rank or {})
        shared = plan.get("shared_files", {}).get("weight_map", {})
        fixed = tuple((name, _check.integer(size, where=name, minimum=0))
                      for name, size in plan.get("fixed_source_bytes", {}).items() if name not in shared)
        passthrough = tuple(DeployedUnit(name.removesuffix(".weight"), name, name.removesuffix(".weight"),
                                        "passthrough", fmt, None, None, _layer(name), None)
                            for name, fmt in plan.get("passthrough", {}).items())
        workspace = tuple((_check.integer(i, where="layer", minimum=0),
                           _check.integer(n, where="reverse workspace", minimum=1))
                          for i, n in (reverse_workspace or {}).items())
        object.__setattr__(self, "plan_inputs_sha256", codec.sha256(plan))
        object.__setattr__(self, "tensor_parallel", tp)
        object.__setattr__(self, "_frames", frames)
        object.__setattr__(self, "_fixed", fixed)
        object.__setattr__(self, "_passthrough", passthrough)
        object.__setattr__(self, "_workspace", workspace)

    def deployed_units(self) -> tuple[DeployedUnit, ...]:
        return tuple(u for f in self._frames for u in f.units) + self._passthrough

    def dispatched_ops(self) -> tuple[DispatchedOp, ...]:
        return tuple(DispatchedOp(f.units[0].module, f.runtime, tuple(u.name for u in f.units))
                     for f in self._frames if f.units[0].kind in ("body", "lm_head"))

    def rank_local_storage(self, tp_size: int = 1, ep_size: int = 1) -> tuple[RankStorage, ...]:
        """Count each deployed frame once. Dense frames repeat across expert groups."""
        tp = _check.integer(tp_size, where="tp_size", minimum=1)
        ep = _check.integer(ep_size, where="ep_size", minimum=1)
        if tp != self.tensor_parallel:
            raise ValueError("tp_size differs from the pinned plan")
        if ep > 1 and not any(f.experts for f in self._frames):
            raise ValueError("ep_size requires a routed stack")
        replicas = [name for name, _ in self._fixed]
        shards: dict[int, list[str]] = defaultdict(list)
        total: Counter[int] = Counter()
        for frame in self._frames:
            module = frame.units[0].module
            if frame.experts % ep:
                raise ValueError(f"{module} experts are not divisible by ep_size={ep}")
            split = False
            for u in frame.units:
                cut = _tp_sharded(u, tp)
                split |= cut
                if u.expert is not None and ep > 1:
                    shards[u.expert // (frame.experts // ep)].append(u.name)
                elif cut:
                    shards[-1].append(u.name)
                else:
                    replicas.append(u.name)
            size = tp * (ep if frame.experts else 1)
            prices = frame.resident
            if len(prices) == 1 and not split and not (frame.experts and ep > 1):
                prices *= size
            if len(prices) != size:
                raise ValueError(f"{module} needs {size} exact rank prices")
            for rank, price in enumerate(prices * (1 if frame.experts else ep)):
                total[rank] += price
        base = sum(n for _, n in self._fixed)
        replicated = tuple(replicas)
        return tuple(RankStorage(t, e, replicated, tuple(shards[-1] + shards[e]), base + total[e * tp + t])
                     for e in range(ep) for t in range(tp))


@dataclass(frozen=True, slots=True)
class VramFitReport:
    worst_layer: int
    persistent_bytes: int
    layer_bytes: int
    workspace_bytes: int
    required_bytes: int
    reserve_bytes: int
    allowance_bytes: int


def check_single_layer_vram_fit(plan_view: PlanView, *, device_bytes: int, uma: bool,
                                reserve_fraction: float = 0.125, per_expert_residency: bool = False) -> VramFitReport:
    """Check the frozen BF16 teacher and the largest simultaneous reverse workspace."""
    _check.integer(device_bytes, where="device_bytes", minimum=1)
    if type(uma) is not bool or type(per_expert_residency) is not bool:
        raise ValueError("uma and per_expert_residency must be booleans")
    if type(reserve_fraction) not in (int, float) or not 0 <= reserve_fraction < 1:
        raise ValueError("reserve_fraction must be in [0, 1)")
    numerator, denominator = reserve_fraction.as_integer_ratio()
    reserve = device_bytes * numerator // denominator
    if uma:
        from .memory_management import CaptureMemoryGuard, DEFAULT_HOST_FLOOR_BYTES

        reserve = max(reserve, DEFAULT_HOST_FLOOR_BYTES + CaptureMemoryGuard.MARGIN_BYTES)
    allowance = device_bytes - reserve
    payload: Counter[int | None] = Counter()
    for name, size in plan_view._fixed:
        if not optional_component(name):
            payload[_layer(name)] += size
    for frame in plan_view._frames:
        first = frame.units[0]
        if first.kind == "mtp":
            continue
        if first.kind == "body" and first.layer is None:
            raise ValueError(f"unknown decoder layer for {first.module}")
        weights: Counter[int | None] = Counter()
        for unit in frame.units:
            if unit.shape is None:
                raise ValueError(f"missing teacher shape for {unit.name}")
            weights[unit.expert] += 2 * prod(unit.shape)
        payload[first.layer] += max(weights.values()) if per_expert_residency else sum(weights.values())
    persistent = payload.pop(None, 0)
    workspace = dict(plan_view._workspace)
    if not payload or not payload.keys() <= workspace.keys():
        raise ValueError("missing reverse workspace for decoder layers")
    worst = max(workspace, key=lambda i: payload[i] + workspace[i])
    required = persistent + payload[worst] + workspace[worst]
    if required > allowance:
        raise ValueError(f"layer {worst} reverse needs {required} bytes, allowance {allowance} bytes "
                         f"(reserve {reserve}, per_expert_residency={per_expert_residency})")
    return VramFitReport(worst, persistent, payload[worst], workspace[worst], required, reserve, allowance)
