"""Read PACT plan inputs without changing their on-disk identity."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
import json
from math import prod
import re
from typing import Any, Literal

from . import pact_campaign_roles as roles
from .activation_operators import candidate_format, grid_family, is_mcw1_format, mcw1_entry_format
from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec
from .model_structure_metadata import read_structure_document
from .pact_planning_contracts import (
    CampaignNumericScope as CampaignNumericScope, NumericClass as NumericClass,
    check_numeric_class_compat as check_numeric_class_compat,
)
from .pact_campaign_roles import PROJECTIONS, embedding_owner, is_embedding_weight
from .pact_embedding import (
    HOST_BF16_FORMAT, embed_host_resident_bytes, embedding_menu, is_raw_embedding_format, lookup_bytes, module_carry_bytes,
    rank_bytes,
)

_check = Contract()
_Doc = Mapping[str, Any]
_Shape = tuple[int, int]
_Kind = Literal["body", "lm_head", "embed_tokens", "mtp", "passthrough"]
_role_formats: Callable[..., tuple[dict[str, str], str]] = roles.module_role_formats
_check_owners: Callable[[dict[str, tuple[str, str]]], None] = roles.require_distinct_block_owners
_component: Callable[[str], str | None] = roles.optional_component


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


def _unit_shape(dims: Sequence[int], name: str) -> _Shape:
    rows, cols = dims
    return (_check.integer(rows, where=f"{name} rows", minimum=1),
            _check.integer(cols, where=f"{name} cols", minimum=1))


def _layer(name: str) -> int | None:
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(match[1]) if match else None


def _stock_units(plan: _Doc, header: _Doc) -> tuple[DeployedUnit, ...]:
    """Stock vocabulary weights need no export entry. Keep their source charge only."""
    entries = plan.get("passthrough", {})
    units = []
    for tensor in plan.get("fixed_source_bytes", {}):
        module = tensor.removesuffix(".weight")
        kind: _Kind
        if is_embedding_weight(tensor):
            kind = "embed_tokens"
        elif tensor == plan.get("output_head_tensor") or (
                module.rsplit(".", 1)[-1] == "lm_head" and not _component(tensor)):
            kind = "lm_head"
        elif tensor in entries:
            kind = "passthrough"
        else:
            continue
        dims = header.get(tensor, {}).get("shape") if kind != "passthrough" else None
        shape = _unit_shape(dims, tensor) if dims is not None else None
        name = tensor if kind == "passthrough" else module
        units.append(DeployedUnit(name, tensor, module, kind, entries.get(tensor, "PASSTHROUGH"),
                                  shape, None, _layer(tensor), None))
    return tuple(units)


def _body_members(plan: _Doc, profile: _Doc | None, topology: _Doc | None) -> dict[str, tuple[str, ...]]:
    if topology is not None:
        if "topology_sha256" in plan and plan["topology_sha256"] != codec.sha256(topology):
            raise ValueError("topology differs from plan_inputs")
        blocks = topology["blocks"]
        grouped = {b["module"]: tuple(b["members"]) for b in blocks}
        if len(grouped) != len(blocks) or grouped.keys() & plan["fixed_members"].keys():
            raise ValueError("duplicate topology module")
        return grouped | {m: tuple(names) for m, names in plan["fixed_members"].items()}

    if profile is None and "profile" in plan:
        profile = json.loads(read_structure_document(plan["profile"]) or "{}")
    fused = {g["target"]: g["members"] for g in (profile or {}).get("fused_groups", ())}
    grouped = {}
    for module in plan["producer_modules"]:
        suffix = next((s for s in fused if module.endswith("." + s)), None)
        grouped[module] = tuple(module.removesuffix(suffix) + part for part in fused[suffix]) if suffix else (module,)
    counts = {m: _check.integer(stack["experts"], where=m, minimum=1) for m, stack in plan["stacks"].items()}
    # The projection identifies the slot. The pinned recipe name can end in w1, w3 or w2.
    routed: dict[str, dict[tuple[int, str], str]] = defaultdict(dict)
    for name, row in plan["expert_units"].items():
        owner = name.rpartition(".")[0]
        while owner and owner not in counts:
            owner = owner.rpartition(".")[0]
        if not owner:
            raise ValueError(f"unknown routed stack for {name}")
        expert = _check.integer(row["expert"], where=name, minimum=0, maximum=counts[owner] - 1)
        role = row["projection"]
        if role not in PROJECTIONS or (expert, role) in routed[owner]:
            raise ValueError(f"unknown or duplicate expert projection at {name}")
        routed[owner][expert, role] = name
    for module, count in counts.items():
        if len(routed[module]) != count * len(PROJECTIONS):
            raise ValueError(f"incomplete routed stack {module}")
        grouped[module] = tuple(routed[module][i, role] for i in range(count) for role in PROJECTIONS)
    return grouped


def _manifest_roles(info: _Doc, tensors: dict[str, str], candidates: Sequence[str]) -> tuple[dict[str, str], dict[str, _Shape]]:
    shapes: dict[str, _Shape] = {}
    for tensor, parts in groupby(info["roles"], key=lambda r: r["tensor"]):
        if tensor not in tensors or tensors[tensor] in shapes:
            raise ValueError(f"unknown or interleaved manifest tensor {tensor}")
        rows = 0
        geometries = set()
        for role in parts:
            n, k = _unit_shape((role["rows"], role["cols"]), tensor)
            if role.get("row_offset", 0) != rows or role.get("padding_rows", 0):
                raise ValueError(f"invalid manifest slice at {tensor}")
            geometries.add((k, role.get("source_rows", n)))
            rows += n
        if geometries != {(k, rows)}:
            raise ValueError(f"incomplete manifest tensor {tensor}")
        shapes[tensors[tensor]] = rows, k
    if tuple(shapes) != tuple(tensors.values()):
        raise ValueError("manifest members differ from the plan")
    formats, _ = _role_formats(info, tensors, candidates=candidates)
    return formats, shapes


def _entry_format(entry: _Doc) -> str:
    if entry.get("body") == "MCW1":
        return mcw1_entry_format(entry)
    return candidate_format(f"{grid_family(entry['grid'])}_R{entry['q256']}", entry.get("activation_contract"),
                            scale_group_k=entry.get("scale_group_k"))


def _vocabulary_partition(rows: int, tp: int, rank: int) -> tuple[int, int, int]:
    from tessera.vocab_geometry import embedding_partition

    partition: Callable[[int, int, int], tuple[int, int, int]] = embedding_partition
    return partition(rows, tp, rank)


def _mcw1_ranks(embedding: _Doc, fmt: str, info: _Doc | None, fitted: object = None) -> list[int]:
    """Stage 0 states closed-form bytes and a kind 1 estimate. An MCW1 export is fitted to the TP ranks
    (``--fit-tp-size``) and states the carries of each rank."""
    shape, planned = embedding["shape"], list(embedding["resident_bytes_by_rank"])
    if planned != lookup_bytes(fmt, shape, len(planned)):
        raise ValueError("embedding rank bytes differ from the MCW1 plan pricing")
    if info is None:
        return planned
    carry = module_carry_bytes(info)
    if carry is None:
        raise ValueError("an MCW1 kind 1 manifest needs its carry bytes")
    exact = lookup_bytes(fmt, shape, len(planned), carry_blob_bytes_by_rank=carry)
    whole, = lookup_bytes(fmt, shape, 1, carry_blob_bytes_by_rank=[sum(carry)])
    if (fitted != len(planned) or info.get("resident_bytes_resident_mode") != whole
            or info.get("resident_bytes_by_rank") != exact):
        raise ValueError("embedding manifest differs from its MCW1 carry pricing or TP fit")
    return exact


def _rank_prices(module: str, prices: Sequence[int] | None, info: _Doc | None,
                 embedding: _Doc, tp: int, *, host_record: _Doc | None = None,
                 has_manifest: bool = False) -> tuple[int, ...]:
    if module == embedding.get("owner"):
        expected = tuple(embedding["resident_bytes_by_rank"])
        if len(expected) != tp or (prices is not None and tuple(prices) != expected):
            raise ValueError("embedding rank bytes differ from plan")
        fmt, (rows, cols) = embedding["format"], embedding["shape"]
        for rank, size in enumerate(expected):
            width, start, stop = _vocabulary_partition(rows, tp, rank)
            _check.integer(size, where=module, minimum=0)
            # A host lookup holds no CUDA bytes; its host bytes are the unpadded rows of each shard.
            valid = (size == width * cols * 2 if fmt == "BF16" else size == 0 if fmt == HOST_BF16_FORMAT
                     else (size > 0) == (start < stop))
            if not valid:
                raise ValueError(f"embedding price differs from rank {rank} ownership")
        expected_host = embed_host_resident_bytes(rows, cols, tp)
        raw_host = embedding.get("host_resident_bytes_by_rank")
        plan_host = raw_host.get(fmt) if isinstance(raw_host, Mapping) else raw_host
        if fmt == HOST_BF16_FORMAT:
            if plan_host is not None and list(plan_host) != expected_host:
                raise ValueError("embedding host bytes differ from the vocabulary shards")
            if has_manifest:
                if not isinstance(host_record, Mapping):
                    raise ValueError("embedding host manifest differs from plan")
                if (host_record.get("tensor") != embedding["tensor"]
                        or host_record.get("placement") != "host_pinned"
                        or [host_record.get("rows"), host_record.get("cols")] != list(embedding["shape"])
                        or host_record.get("resident_bytes") != 0
                        or list(host_record.get("resident_bytes_by_rank", ())) != [0] * tp
                        or list(host_record.get("host_resident_bytes_by_rank", ())) != expected_host
                        or host_record.get("host_resident_bytes") != sum(expected_host)):
                    raise ValueError("embedding host manifest differs from the vocabulary shards")
        elif host_record is not None:
            raise ValueError("unexpected host_pinned_modules record for non-host embedding")
        if info is not None:
            whole = _check.integer(info["resident_bytes_resident_mode"], where=module, minimum=1)
            fitted = tuple(info["resident_bytes_by_rank"])
            if (tp == 1 and expected != (whole,)) or fitted not in (expected, (whole,)):
                raise ValueError("embedding manifest differs from plan")
        return expected
    if prices is None and info and "resident_bytes_resident_mode" in info:
        prices = (info["resident_bytes_resident_mode"],)
    return tuple(_check.integer(n, where=f"{module} resident bytes", minimum=1) for n in prices or ())


def _stock_bytes(plan: _Doc, topology: _Doc | None, manifest: _Doc | None, fixed: dict[str, int],
                 units: tuple[DeployedUnit, ...], source_total: int) -> tuple[int, ...] | None:
    """Stage 0 estimates TP1 from the checkpoint. TP>1 pins the stock prices directly."""
    tp: int = plan["tensor_parallel"]
    stock: list[int] = []
    if topology and "fixed_resident" in topology:
        stock = [_check.integer(n, where="fixed_resident", minimum=0) for n in topology["fixed_resident"]]
        if len(stock) != tp:
            raise ValueError("fixed_resident differs from the plan ranks")
        if tp == 1:
            emb = plan.get("embedding", {})
            ranks = emb.get("resident_bytes_by_rank", [0])
            gather = (ranks[emb["reference_format"]] if "formats" in emb else ranks)[0]
            if stock[0] != source_total + gather:
                raise ValueError("fixed_resident differs from the Stage 0 inventory")
    if tp == 1 or not stock:
        total = sum(fixed.values())
        for unit in units:
            if unit.kind == "passthrough" or unit.tensor not in fixed:
                continue
            if unit.shape is None:
                return None
            rows, cols = unit.shape
            width, _, _ = _vocabulary_partition(rows, tp, 0)
            size = fixed[unit.tensor]
            if not size or size % (rows * cols):
                raise ValueError(f"invalid vocabulary bytes for {unit.tensor}")
            total += width * (size // rows) - size
        stock = [total] * tp
    fit = (manifest or {}).get("totals", {}).get("per_rank")
    if fit and "mtp_plan" in plan:
        size = _check.integer(fit["tp_size"], where="manifest tp_size", minimum=1)
        copies = {_check.integer(r["rank"], where="rank", minimum=0, maximum=size - 1):
                  _check.integer(r["items"]["mtp_draft_embed_head_duplicate_bytes"], where="MTP copy", minimum=0)
                  for r in fit["ranks"]}
        if not len(copies) == size == len(fit["ranks"]) or (size != tp and (size != 1 or any(copies.values()))):
            raise ValueError("MTP copy prices differ from the plan ranks")
        for rank, price in copies.items():
            stock[rank] += price
    return tuple(stock)


def _frames(plan: _Doc, profile: _Doc | None, manifest: _Doc | None, topology: _Doc | None,
            header: _Doc, prices: Mapping[str, Sequence[int]]) -> tuple[_Frame, ...]:
    if ("embedding_format" in plan and "embedding" not in plan) or ("mtp_formats" in plan and "mtp_plan" not in plan):
        raise ValueError("sidecar selections require the materialized plan_inputs")
    members = _body_members(plan, profile, topology)
    native = dict(plan["producer_modules"])
    native.update({m: s["source"] for m, s in plan["stacks"].items()})
    if (lane := plan.get("lane", "tessera")) != "tessera":
        raise ValueError(f"plan_view requires a tessera plan, got lane={lane!r}")
    runtime = dict(plan["runtime_modules"])
    if (not members or members.keys() != runtime.keys() or members.keys() != native.keys()
            or plan["producer_modules"].keys() & plan["stacks"].keys()):
        raise ValueError("body owners differ from plan")
    sources = dict(plan["source_keys"])
    experts = dict(plan["expert_units"])
    stacks = dict(plan["stacks"])
    head = plan.get("output_head_tensor", sources.get("lm_head"))
    if head and head not in sources.values() and head not in plan.get("fixed_source_bytes", {}):
        raise ValueError("output head is missing from the plan")
    fixed = {}
    for module, names in plan["fixed_members"].items():
        if members.get(module) != tuple(names):
            raise ValueError(f"wrong fixed members for {module}")
        keys = (native[module],) if module in stacks else (sources[n] for n in names)
        fixed[module], = {_entry_format(plan["fixed_entries"][k]) for k in keys}
        if topology and topology["fixed_wire_manifest"].get(module) != fixed[module]:
            raise ValueError(f"wrong topology format for {module}")

    embedding: _Doc = _check.mapping(plan.get("embedding", {}), where="embedding")
    mtp: _Doc = _check.mapping(plan.get("mtp_plan", {}), where="mtp_plan")
    raw_lookup = None
    if "embedding" in plan:
        owner = embedding_owner(_check.string(embedding.get("tensor"), where="embedding tensor"))
        if owner != embedding.get("owner") or owner in members:
            raise ValueError("invalid embedding owner")
        members[owner] = (owner,)
        sources[owner] = embedding["tensor"]
        native[owner], runtime[owner] = owner, embedding["runtime_module"]
        if "formats" in embedding:
            fmt = embedding["reference_format"]
            if manifest is not None:
                info = manifest["modules"].get(owner)
                fmt = (_role_formats(info, {sources[owner]: owner}, candidates=embedding["formats"])[0][owner]
                       if info is not None else HOST_BF16_FORMAT if manifest.get("host_pinned_modules") else "BF16")
            # A manifest that pins the lookup was exported for the discrete target that Stage 3 priced.
            pinned = manifest is not None and bool(manifest.get("host_pinned_modules"))
            if fmt not in embedding_menu(embedding, plan.get("unified_memory", False if pinned else None)):
                raise ValueError("unplanned embedding format")
            if is_raw_embedding_format(fmt):
                raw_lookup = owner
            by_rank = embedding["resident_bytes_by_rank"]
            ranks = by_rank[fmt] if fmt in by_rank else rank_bytes(embedding, fmt)
            embedding = dict(embedding, format=fmt, entry=embedding["entries"].get(fmt),
                             resident_bytes_by_rank=ranks)
        fixed[owner] = _check.string(embedding["format"], where="embedding format")
        if is_mcw1_format(fixed[owner]):
            lookup = manifest["modules"].get(owner) if manifest is not None else None
            fitted = (manifest or {}).get("totals", {}).get("per_rank", {}).get("tp_size")
            embedding = dict(embedding, resident_bytes_by_rank=_mcw1_ranks(embedding, fixed[owner], lookup, fitted))
        if not raw_lookup and _entry_format(embedding["entry"]) != fixed[owner]:
            raise ValueError("embedding format differs from entry")
    if "mtp_plan" in plan:
        draft = mtp.get("formats", {})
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

    if head:
        for m, names in members.items():
            if len(names) == 1 and sources.get(names[0]) == head:
                native[m] = runtime[m]
    _check_owners({m: (native[m], runtime[m]) for m in members})
    sources.update({n: row["tensor"] for n, row in experts.items()})
    names_all = [n for names in members.values() for n in names]
    if (set(names_all) != sources.keys() or len(names_all) != len(sources)
            or len(set(sources.values())) != len(sources)):
        raise ValueError("unit roster differs from plan sources")
    if manifest is not None and ("export_partition" in manifest or set(native.values()) - {raw_lookup} != manifest["modules"].keys()):
        raise ValueError("incomplete or unexpected manifest modules")
    if not prices.keys() <= members.keys():
        raise ValueError("unknown resident price owner")

    layers = {b["module"]: b["layer_index"] for b in (topology or {}).get("blocks", ()) if "layer_index" in b}
    menus = {b["module"]: tuple(f for _, f in b["candidate_formats"])
             for b in (topology or {}).get("blocks", ()) if b.get("candidate_formats")}
    frames = []
    for m, names in members.items():
        if not names:
            raise ValueError(f"empty module {m}")
        info = manifest["modules"].get(native[m]) if manifest is not None else None
        formats: dict[str, str] = {}
        shapes: dict[str, _Shape] = {}
        if manifest is not None and m != raw_lookup:
            if not info:
                raise ValueError(f"missing manifest roles for {m}")
            candidates = (fixed[m],) if m in fixed else menus.get(m, tuple(plan.get("format_entries", ())))
            formats, shapes = _manifest_roles(info, {sources[n]: n for n in names}, candidates)
        count = _check.integer(stacks[m]["experts"], where=m, minimum=1) if m in stacks else 0
        if count and len(names) != len(PROJECTIONS) * count:
            raise ValueError(f"incomplete routed stack {m}")
        kind: _Kind = ("mtp" if m in mtp.get("formats", {}) else "embed_tokens" if m == embedding.get("owner")
                       else "lm_head" if sources[names[0]] == head else "body")
        layer = layers.get(m, stacks.get(m, {}).get("layer", _layer(m))) if kind == "body" else None
        if layer is not None:
            _check.integer(layer, where=m, minimum=0)
        units = []
        for i, name in enumerate(names):
            tensor = sources[name]
            expert = None
            shape = shapes.get(name)
            if count:
                row = experts[name]
                expert = _check.integer(row["expert"], where=name, minimum=0)
                index, projection = divmod(i, len(PROJECTIONS))
                if (expert, row["projection"]) != (index, PROJECTIONS[projection]):
                    raise ValueError(f"wrong expert ownership at {name}")
                dims = (row["rows"], row["cols"])
            elif kind == "embed_tokens":
                dims = embedding["shape"]
            else:
                dims = header.get(tensor, {}).get("shape")
            if dims is not None:
                declared = _unit_shape(dims, name)
                if shape and declared != shape:
                    raise ValueError(f"manifest shape differs at {name}")
                shape = declared
            local = plan.get("rank_shapes", {}).get(name)
            fmt = formats.get(name, fixed.get(m))
            if m in fixed and fmt != fixed[m]:
                raise ValueError(f"wrong fixed format for {m}")
            units.append(DeployedUnit(name, tensor, m, kind, fmt, shape,
                                      _unit_shape(local, name) if local is not None else None, layer, expert))
        host_modules = (manifest.get("host_pinned_modules") or {}) if manifest is not None else {}
        host_record = host_modules.get(m)
        if manifest is not None and m == embedding.get("owner") and host_modules and host_record is None:
            raise ValueError("embedding host manifest names a different owner")
        resident = _rank_prices(m, prices.get(m), info, embedding, plan["tensor_parallel"],
                                host_record=host_record, has_manifest=manifest is not None)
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
    Stock vocabulary needs the header unless the plan supplies TP>1 rank prices.
    For sharded frames supply exact module prices in EP-major, TP-minor order.
    The optional reverse workspace maps decoder indices to graph and scratch bytes.
    Use the next index for the head. Include the prelude and pending writes in each peak.
    """

    plan_inputs_sha256: str
    tensor_parallel: int
    _frames: tuple[_Frame, ...]
    _fixed: tuple[tuple[str, int], ...]
    _stock: tuple[int, ...] | None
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
        source = plan.get("fixed_source_bytes", {})
        passthroughs = plan.get("passthrough", {})
        if (not passthroughs.keys() <= source.keys() or not shared.keys() <= source.keys()
                or not set(passthroughs.values()) <= {"PASSTHROUGH", "BF16"}
                or any(u.tensor in source for f in frames for u in f.units)):
            raise ValueError("invalid fixed source ownership")
        components = {None, "mtp"} if "mtp_plan" in plan else {None}
        inventory = {name: _check.integer(size, where=name, minimum=0) for name, size in source.items()
                     if name not in shared}
        fixed = {name: size for name, size in inventory.items() if _component(name) in components}
        passthrough = _stock_units(plan, header or {})
        workspace = tuple((_check.integer(i, where="layer", minimum=0),
                           _check.integer(n, where="reverse workspace", minimum=1))
                          for i, n in (reverse_workspace or {}).items())
        object.__setattr__(self, "plan_inputs_sha256", codec.sha256_streamed(plan))
        object.__setattr__(self, "tensor_parallel", tp)
        object.__setattr__(self, "_frames", frames)
        object.__setattr__(self, "_fixed", tuple(fixed.items()))
        stock = _stock_bytes(plan, topology, manifest, fixed, passthrough, sum(inventory.values()))
        object.__setattr__(self, "_stock", stock)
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
        stock_bytes = self._stock
        if stock_bytes is None:
            raise ValueError("stock vocabulary needs the checkpoint header or TP>1 fixed_resident")
        stock = {u.tensor: u for u in self._passthrough}
        replicas = []
        tp_shards: list[str] = []
        for tensor, _ in self._fixed:
            unit = stock.get(tensor)
            if unit and tp > 1 and unit.kind in ("lm_head", "embed_tokens"):
                tp_shards.append(unit.name)
            else:
                replicas.append(unit.name if unit else tensor)
        ep_shards: dict[int, list[str]] = defaultdict(list)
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
                    ep_shards[u.expert // (frame.experts // ep)].append(u.name)
                elif cut:
                    tp_shards.append(u.name)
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
        replicated = tuple(replicas)
        return tuple(RankStorage(t, e, replicated, tuple(tp_shards + ep_shards[e]), stock_bytes[t] + total[e * tp + t])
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
    reserve = (device_bytes * numerator + denominator - 1) // denominator
    if uma:
        from .memory_management import CaptureMemoryGuard, DEFAULT_HOST_FLOOR_BYTES

        reserve = max(reserve, DEFAULT_HOST_FLOOR_BYTES + CaptureMemoryGuard.MARGIN_BYTES)
    allowance = device_bytes - reserve
    payload: Counter[int | None] = Counter()
    for name, size in plan_view._fixed:
        if not _component(name):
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
    persistent = payload[None]
    layers = {i for i in payload if i is not None}
    workspace = dict(plan_view._workspace)
    if not layers or not layers <= workspace.keys():
        raise ValueError("missing reverse workspace for decoder layers")
    head = any(f.units[0].kind == "lm_head" for f in plan_view._frames) or any(
        u.kind == "lm_head" for u in plan_view._passthrough)
    if head and max(layers) + 1 not in workspace:
        raise ValueError("missing reverse workspace for lm_head")
    worst = max(workspace, key=lambda i: payload[i] + workspace[i])
    required = persistent + payload[worst] + workspace[worst]
    if required > allowance:
        raise ValueError(f"layer {worst} reverse needs {required} bytes, allowance {allowance} bytes "
                         f"(reserve {reserve}, per_expert_residency={per_expert_residency})")
    return VramFitReport(worst, persistent, payload[worst], workspace[worst], required, reserve, allowance)
