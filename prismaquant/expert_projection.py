"""Bind complete routed stacks to whole source tensors and verify the live weights."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .digests import DIRECT_ASCII_SPACED_LAX
from .stage_inputs import ExpertProjectionError, SOURCE_IDENTITY_KEYS, require_source_identity


PROJECTION_SCHEMA = "prismaquant.source_expert_projection.v1"
SOURCE_LAYOUT_UNPACKED = "unpacked_per_expert"
WHOLE_SELECTOR = "whole"
UNIT_IDENTITY_KEYS = ("cols", "expert", "group", "projection", "rows",
                      "source_layout", "source_slice", "source_tensor", "tensor")
PROJECTION_KEY = "expert_projection"
CARRIED_PROJECTION_SCHEMA = "prismaquant.expert_projection.v1"
_EXPERT_ROLES = {
    "gate_proj": ("gate_proj", "w13"), "w1": ("gate_proj", "w13"),
    "up_proj": ("up_proj", "w13"), "w3": ("up_proj", "w13"),
    "down_proj": ("down_proj", "w2"), "w2": ("down_proj", "w2"),
}


def unit_name_of(tensor: str) -> str:
    """Return the logical name without the weight suffix."""
    if not isinstance(tensor, str) or not tensor.endswith(".weight") or len(tensor) <= 7:
        raise ExpertProjectionError(f"producer unit tensor must end with .weight: {tensor!r}")
    return tensor[:-len(".weight")]


def _validate_unit(stack: str, record: Any, declared_units: Mapping[str, tuple[int, int]],
                   tensors: Mapping[str, str]) -> tuple[str, dict]:
    if not isinstance(record, Mapping):
        raise ExpertProjectionError(f"{stack}: producer unit record is not an object")
    missing = set(UNIT_IDENTITY_KEYS) - set(record)
    if missing:
        raise ExpertProjectionError(
            f"{stack}: producer unit record lacks {sorted(missing)}")
    name = unit_name_of(record["tensor"])
    if record["source_layout"] != SOURCE_LAYOUT_UNPACKED:
        raise ExpertProjectionError(
            f"{name}: producer projects source layout {record['source_layout']!r}; this "
            f"bridge executes only {SOURCE_LAYOUT_UNPACKED!r} units, because slicing a "
            "packed source tensor here would be a second home for the producer's "
            "packed_expert_weight")
    if record["source_tensor"] != record["tensor"]:
        raise ExpertProjectionError(
            f"{name}: producer source tensor {record['source_tensor']!r} is not the unit "
            "tensor; an unpacked unit is its own whole source tensor")
    expert = record["expert"]
    if type(expert) is not int or expert < 0:
        raise ExpertProjectionError(f"{name}: producer expert id must be a non-negative int")
    expected_slice = {"expert": expert, "selector": WHOLE_SELECTOR, "transpose": False}
    selector = record["source_slice"]
    if (selector != expected_slice or type(selector["expert"]) is not int
            or selector["transpose"] is not False):
        raise ExpertProjectionError(
            f"{name}: producer source slice {record['source_slice']!r} is not the whole "
            f"unpacked tensor {expected_slice!r}")
    for key in ("projection", "group"):
        if not isinstance(record[key], str) or not record[key]:
            raise ExpertProjectionError(f"{name}: producer unit {key} must be a non-empty string")
    leaf = name.rsplit(".", 1)[-1]
    if (name != f"{stack}.{expert}.{leaf}"
            or _EXPERT_ROLES.get(leaf) != (record["projection"], record["group"])):
        raise ExpertProjectionError(f"{name}: stack, expert or projection role differs from its source tensor")
    if name not in declared_units:
        raise ExpertProjectionError(
            f"{name}: producer projects a unit the profile does not declare in stack {stack}")
    rows, cols = record["rows"], record["cols"]
    if type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0:
        raise ExpertProjectionError(f"{name}: producer rows/cols must be positive ints")
    if (rows, cols) != tuple(declared_units[name]):
        raise ExpertProjectionError(
            f"{name}: producer geometry [{rows}, {cols}] disagrees with the declared source "
            f"unit {list(declared_units[name])}")
    if record["source_tensor"] not in tensors:
        raise ExpertProjectionError(
            f"{name}: producer source tensor is not in the hashed checkpoint roster")
    return name, {key: record[key] for key in UNIT_IDENTITY_KEYS}


def bind_expert_projection(projection: Any, *,
                           declared: Mapping[str, Mapping[str, tuple[int, int]]],
                           allow_unrequested_stacks: bool = False,
                           ) -> dict[str, dict[str, dict]]:
    """Bind the producer's projection to PrismaQuant's declared units, exactly.

    ``declared`` is ``{stack: {unit_qname: (rows, cols)}}`` from the profile's
    packed split -- the units PrismaQuant prices or selected.  Every declared
    stack must be projected, and each projected stack must cover exactly its
    declared units with the same geometry: a stack executes whole, so a
    projection covering more or fewer experts than the profile declares is a
    projection of a different tensor.  Returns ``{stack: {unit_qname: unit
    record}}`` with the record trimmed to the keys the producer seals.
    """
    if not isinstance(projection, Mapping):
        raise ExpertProjectionError("producer projection is not an object")
    if projection.get("schema") != PROJECTION_SCHEMA:
        raise ExpertProjectionError(
            f"producer projection schema {projection.get('schema')!r} is not "
            f"{PROJECTION_SCHEMA!r}")
    if not {"schema", "stacks", "source"} <= set(projection):
        raise ExpertProjectionError("producer projection must carry schema, stacks and source")
    source = require_source_identity(projection["source"])
    stacks = projection["stacks"]
    if not isinstance(stacks, Mapping):
        raise ExpertProjectionError("producer projection stacks must be an object")
    if not declared:
        raise ExpertProjectionError("no declared stacks to bind")
    missing = sorted(set(declared) - set(stacks))
    if missing:
        raise ExpertProjectionError(
            f"producer projection does not plan stacks {missing}; their units are refused")
    extra = sorted(set(stacks) - set(declared))
    if extra and not allow_unrequested_stacks:
        raise ExpertProjectionError(
            f"producer projection plans stacks that were not requested: {extra}")
    bound: dict[str, dict[str, dict]] = {}
    for stack in sorted(declared):
        entry = stacks[stack]
        if not isinstance(entry, Mapping) or not isinstance(entry.get("units"), list):
            raise ExpertProjectionError(f"{stack}: producer stack entry lacks a units list")
        if entry.get("source_layout") != SOURCE_LAYOUT_UNPACKED:
            raise ExpertProjectionError(
                f"{stack}: producer stack source layout {entry.get('source_layout')!r} is "
                f"not {SOURCE_LAYOUT_UNPACKED!r}; this bridge does not slice packed sources")
        units: dict[str, dict] = {}
        experts: set[int] = set()
        for record in entry["units"]:
            name, trimmed = _validate_unit(stack, record, declared[stack], source["tensors"])
            if name in units:
                raise ExpertProjectionError(f"{name}: producer projects the unit twice")
            units[name] = trimmed
            experts.add(int(trimmed["expert"]))
        undeclared = sorted(set(declared[stack]) - set(units))
        if undeclared:
            raise ExpertProjectionError(
                f"{stack}: producer projection does not cover declared units {undeclared}")
        # Refuse missing or noncontiguous expert IDs.
        planned = entry.get("experts")
        if type(planned) is not int or planned != len(experts) or sorted(experts) != list(range(planned)):
            raise ExpertProjectionError(
                f"{stack}: producer stack experts {planned!r} disagree with its units' "
                f"experts {sorted(experts)}")
        bound[stack] = units
    return bound


def carried_projection(projection: Mapping[str, Any], bound: Mapping[str, Mapping[str, dict]]) -> dict:
    """Carry the source facts and the exact checked membership."""
    return {
        "schema": CARRIED_PROJECTION_SCHEMA,
        "producer": json.loads(DIRECT_ASCII_SPACED_LAX.text(projection)),
        "stacks": {stack: {name: dict(unit) for name, unit in sorted(units.items())}
                   for stack, units in sorted(bound.items())},
    }


def carried_units(carried: Any) -> tuple[dict, dict[str, dict], dict[str, str]]:
    """Read a carried projection block back: ``(source, units, stack_of)``.

    Every unit is re-validated against the producer's own answer inside the
    block, so a hand-edited allocation cannot carry a unit the producer never
    projected.
    """
    if not isinstance(carried, Mapping) or carried.get("schema") != CARRIED_PROJECTION_SCHEMA:
        raise ExpertProjectionError(
            "allocation carries no producer expert projection "
            f"({PROJECTION_KEY}: {CARRIED_PROJECTION_SCHEMA})")
    stacks = carried.get("stacks")
    if not isinstance(stacks, Mapping) or not stacks:
        raise ExpertProjectionError("carried expert projection names no stacks")
    declared = {}
    for stack, units in stacks.items():
        if not isinstance(units, Mapping):
            raise ExpertProjectionError(f"{stack}: carried stack is not an object")
        declared[stack] = {}
        for name, unit in units.items():
            if not isinstance(unit, Mapping) or set(unit) != set(UNIT_IDENTITY_KEYS):
                raise ExpertProjectionError(f"{name}: carried unit record is not sealed")
            declared[stack][name] = (unit["rows"], unit["cols"])
    bound = bind_expert_projection(carried.get("producer"), declared=declared,
                                   allow_unrequested_stacks=True)
    for stack, units in bound.items():
        for name, unit in units.items():
            if dict(stacks[stack][name]) != unit:
                raise ExpertProjectionError(
                    f"{name}: carried unit record disagrees with the producer's projection")
    source = require_source_identity(carried["producer"]["source"])
    units_flat = {name: unit for units in bound.values() for name, unit in units.items()}
    stack_of = {name: stack for stack, units in bound.items() for name in units}
    return source, units_flat, stack_of


# ---------------------------------------------------------------------------
# The source bytes the producer will read
# ---------------------------------------------------------------------------
def source_unit_weight(model_path: str | Path, source: Mapping[str, Any], unit: Mapping[str, Any],
                       *, source_authentication=None):
    """Read through the same mapped source owner as a layer load."""
    from .layer_streaming import _source_safe_open

    tensor = unit["source_tensor"]
    try:
        file = source["tensors"][tensor]
    except KeyError:
        raise ExpertProjectionError(f"{tensor}: not in the producer's hashed tensor roster")
    if not isinstance(file, str) or Path(file).name != file or file in ("", ".", ".."):
        raise ExpertProjectionError(f"{tensor}: invalid shard name")
    path = Path(model_path) / file
    context = (_source_safe_open(str(path), framework="pt", device="cpu")
               if source_authentication is None else
               _source_safe_open(path, source_authentication=source_authentication,
                                 framework="pt", device="cpu"))
    with context as handle:
        if tensor not in handle.keys():
            raise ExpertProjectionError(f"{tensor}: absent from {path}")
        weight = handle.get_tensor(tensor)
    if list(weight.shape) != [unit["rows"], unit["cols"]]:
        raise ExpertProjectionError(
            f"{tensor}: source shape {list(weight.shape)} disagrees with the projection "
            f"[{unit['rows']}, {unit['cols']}]")
    return weight.contiguous()


def declared_stacks_from_members(members: Sequence[Any]) -> dict[str, dict[str, tuple[int, int]]]:
    """``{stack: {qname: (rows, cols)}}`` from ``PackedExpertProjection`` members.

    The stack is the packed module's own name (``<block>.experts``), which is
    also the producer's stack name for the unpacked checkpoint.
    """
    declared: dict[str, dict[str, tuple[int, int]]] = {}
    for member in members:
        shape = tuple(int(dim) for dim in member.weight.shape)
        if len(shape) != 2:
            raise ExpertProjectionError(
                f"{member.qname}: declared packed projection is not 2-D: {list(shape)}")
        stack = declared.setdefault(member.module_qname, {})
        if member.qname in stack:
            raise ExpertProjectionError(f"{member.qname}: the profile declares this projection twice")
        stack[member.qname] = shape
    return declared


def _source_expert_projection(population, model_path, snapshot):
    """Read the authenticated checkpoint inventory and the declared stack geometry."""
    from .checkpoint_identity import source_identity
    from .streamed_model_identity import checkpoint_shard_headers

    source = source_identity(Path(model_path), snapshot=snapshot)
    headers = checkpoint_shard_headers(model_path, source["tensors"])
    stacks = {}
    for tensor in source["tensors"]:
        parts = tensor.rsplit(".", 3)
        if len(parts) != 4 or parts[0] not in population.declared or parts[3] != "weight":
            continue
        if tensor.removesuffix(".weight") not in population.declared[parts[0]]:
            raise ExpertProjectionError(f"{tensor}: source member is missing from the declared stack")
    for stack, declared in population.declared.items():
        units, experts = [], set()
        for name, shape in sorted(declared.items()):
            tensor = name + ".weight"
            parent, index, role = name.rsplit(".", 2)
            if parent != stack or not index.isdecimal() or role not in _EXPERT_ROLES:
                raise ExpertProjectionError(f"{name}: undeclared expert role or stack")
            shard = source["tensors"].get(tensor)
            metadata = headers[shard][tensor] if shard is not None else None
            if not isinstance(metadata, dict) or metadata.get("shape") != list(shape):
                raise ExpertProjectionError(f"{name}: source header does not match declared geometry {shape}")
            expert = int(index)
            projection, group = _EXPERT_ROLES[role]
            experts.add(expert)
            units.append(dict(tensor=tensor, source_tensor=tensor, source_layout=SOURCE_LAYOUT_UNPACKED,
                              source_slice=dict(expert=expert, selector=WHOLE_SELECTOR, transpose=False),
                              expert=expert, projection=projection, group=group, rows=shape[0], cols=shape[1]))
        stacks[stack] = dict(source_layout=SOURCE_LAYOUT_UNPACKED, experts=len(experts), units=units)
    snapshot.require_unchanged()
    return dict(schema=PROJECTION_SCHEMA, stacks=stacks, source=source)


def project_capture_experts(population, *, weights, model_path, measured=None, projection=None,
                            resource_check=None, release_source_pages=False, source_authentication=None,
                            source_snapshot=None):
    """Bind the whole population. Read only the live weights selected for this pass."""
    if projection is None:
        from .checkpoint_identity import SourceSnapshot
        from .file_identity import file_stat_signature

        if source_snapshot is None:
            source_snapshot = SourceSnapshot(Path(model_path), lambda path: file_stat_signature(path.stat()))
        answer = _source_expert_projection(population, model_path, source_snapshot)
    else:
        carried_units(projection)
        answer = projection["producer"]
    bound = bind_expert_projection(answer, declared=population.declared)
    if projection is not None and projection["stacks"] != bound:
        raise ExpertProjectionError("the census projection differs from the declared population")
    checked = checked_projected_units(
        bound, weights=weights, model_path=model_path, source=answer["source"], measured=measured,
        resource_check=resource_check, release_source_pages=release_source_pages,
        source_authentication=source_authentication)
    if source_snapshot is not None:
        source_snapshot.require_unchanged()
    return carried_projection(answer, bound), checked


def _measured_projected_units(bound, measured=None) -> dict[str, dict]:
    units = {name: unit for _, members in sorted(bound.items()) for name, unit in sorted(members.items())
             if measured is None or name in measured}
    if measured is not None and set(measured) != set(units):
        raise ExpertProjectionError("the selection names undeclared expert units")
    return units


PROJECTED_BYTES_REFUSAL = (
    "The live expert view disagrees byte-for-byte with the source tensor for {units}.")


def _check_projected_unit(name, unit, *, live, model_path, source,
                          release_source_pages=False, source_authentication=None):
    """Read one unit's source tensor and compare it byte-for-byte with ``live``.

    Returns ``None`` when the two are equal, else the mismatch description the
    refusal names. The bytes read are the shard the producer hashed, through
    the owner the snapshot read it with. With ``release_source_pages`` the
    unit's own consumed span is advised away once its bytes are read. Nothing
    here reserves memory: the serial caller reserves around it.
    """
    check = _start_projected_unit_check(
        name, unit, live=live, model_path=model_path, source=source,
        release_source_pages=release_source_pages,
        source_authentication=source_authentication)
    return _settle_projected_unit_checks([check])[0]


class _UnitCheck:
    """One unit's comparison: decided on the host, or a device flag to read later."""

    __slots__ = ("description", "differs", "flag", "pinned")

    def __init__(self, description, *, differs=None, flag=None, pinned=None):
        self.description = description
        self.differs = differs
        self.flag = flag
        self.pinned = pinned


def _device_comparable(dtype) -> bool:
    """Whether ``!=`` on the device is the element comparison ``torch.equal`` makes.

    Floating and integer dtypes compare elementwise in both, NaN unequal and
    signed zeros equal. Any other dtype keeps the host comparison.
    """
    import torch
    return dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64,
                     torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
                     torch.bool)


def _device_differs(live, staged):
    """A 0-d device flag: does any element of ``live`` differ from ``staged``."""
    import torch
    return torch.ne(live, staged).any()


def _host_differs(live, weight) -> bool:
    import torch
    return not torch.equal(live.cpu(), weight)


def _start_projected_unit_check(name, unit, *, live, model_path, source,
                                release_source_pages=False, source_authentication=None):
    """Read one unit's source tensor and start its comparison with ``live``.

    A unit whose dtype or shape differs is decided at once. A device-resident
    ``live`` of a comparable dtype is compared on its device: the source bytes
    are staged through pinned host memory, copied without blocking, and the
    verdict stays a device flag until ``_settle_projected_unit_checks`` reads
    every flag with one sync (PQ #1931's pattern; PQ #1935). Anything else is
    compared on the host, as before. The unit's pages are advised away once
    its bytes are staged: the copy no longer reads them.
    """
    import torch

    live = live.detach()
    if live.device.type == "cuda" and _device_comparable(live.dtype):
        check = _prepare_device_projected_check(name, unit,
            live_shape=tuple(live.shape), live_dtype=live.dtype,
            model_path=model_path, source=source,
            release_source_pages=release_source_pages,
            source_authentication=source_authentication)
        if check.pinned is not None:
            _launch_prepared_projected_check(check, live)
            check.pinned = None
        return check
    weight, release = _read_projected_unit(
        name, unit, model_path=model_path, source=source,
        release_source_pages=release_source_pages,
        source_authentication=source_authentication)
    live = live.detach()
    description = (f"{name} (live {tuple(live.shape)} {live.dtype} vs source "
                   f"{unit['source_tensor']} {tuple(weight.shape)} {weight.dtype})")
    if live.dtype != weight.dtype or live.shape != weight.shape:
        return _UnitCheck(description, differs=True)
    if live.device.type != "cuda" or not _device_comparable(live.dtype):
        differs = _host_differs(live, weight)
        if not differs:
            del weight
            release()
        return _UnitCheck(description, differs=differs)


def _prepare_device_projected_check(name, unit, *, live_shape, live_dtype,
                                    model_path, source, release_source_pages,
                                    source_authentication, cancelled=lambda:False):
    """CPU preparation only; the caller owns authenticated whole-file residency."""
    import torch
    from concurrent.futures import CancelledError
    weight = pinned = release = None
    try:
        if cancelled():
            raise CancelledError('projected preparation cancelled before source read')
        weight, release = _read_projected_unit(name, unit, model_path=model_path,
            source=source, release_source_pages=release_source_pages,
            source_authentication=source_authentication)
        description = (f"{name} (live {tuple(live_shape)} {live_dtype} vs source "
            f"{unit['source_tensor']} {tuple(weight.shape)} {weight.dtype})")
        if live_dtype != weight.dtype or tuple(live_shape) != tuple(weight.shape):
            return _UnitCheck(description, differs=True)
        if cancelled():
            raise CancelledError('projected preparation cancelled before private copy')
        pinned = torch.empty_like(weight, pin_memory=True)
        pinned.copy_(weight)
        weight = None
        if cancelled():
            raise CancelledError('projected preparation cancelled after private copy')
        return _UnitCheck(description, pinned=pinned)
    finally:
        # Failed futures must not retain native source aliases in their traceback.
        weight = pinned = None
        if release is not None:
            release()


def _launch_prepared_projected_check(check, live):
    """The ordered coordinator alone enqueues CUDA work."""
    staged = check.pinned.to(live.device, non_blocking=True)
    check.flag = _device_differs(live.detach(), staged)
    return staged


def _projected_cuda_reservation(weights):
    """Bound native CUDA reserved growth without assuming cache or stream reuse.

    The guard reads segments, not tensor payloads. Charge a fresh segment for
    EVERY allocation in the pass; a freed mask/staging block can remain cached.
    Native sizing is from PyTorch c10/core/AllocatorConfig.h and
    cuda/CUDACachingAllocator.cpp (round_size/get_allocation_size): 512-byte
    blocks, 2-MiB small segments, 20-MiB medium segments, 2-MiB large rounding.
    Nondefault allocators/settings need their own reviewed residency bound.
    """
    import torch

    eligible = [live for live in weights
                if live.device.type == 'cuda' and _device_comparable(live.dtype)]
    if not eligible:
        return 0
    refusal = ('parallel projected preparation requires the default native CUDA '
               'allocator residency model')
    if torch.cuda.get_allocator_backend() != 'native':
        raise RuntimeError(refusal)
    settings = torch.cuda.memory._snapshot().get('allocator_settings', {})
    # parseArgs("") resets the displayed string, not all effective settings.
    # Qualified 2.11 snapshot serialization casts SIZE_MAX to signed int64 (-1)
    # and emits the 16 1-MiB..64-GiB rounding intervals as power-of-two keys.
    intervals = (64 * 1024**3 // 1024**2).bit_length() - 1
    defaults = {'PYTORCH_CUDA_ALLOC_CONF': '', 'expandable_segments': False,
                'max_split_size': -1, 'garbage_collection_threshold': 0.0,
                'roundup_power2_divisions': {str(1 << i): 0 for i in range(intervals)}}
    if not isinstance(settings, dict):
        raise RuntimeError(refusal)
    for field, default in defaults.items():
        value = settings.get(field)
        if type(value) is not type(default) or value != default:
            raise RuntimeError(f'{refusal}: unpriced effective {field}')
    # Dict equality alone would accept False in place of the native integer 0.
    if any(type(value) is not int for value in settings['roundup_power2_divisions'].values()):
        raise RuntimeError(f'{refusal}: unpriced effective roundup_power2_divisions')
    # The snapshot omits these sticky sizes. Read them from the executing
    # libC10 through its public getters; never infer them from configuration text.
    from .kernels import cuda_allocator_state
    try:
        sizing = cuda_allocator_state.sizing()
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(f'{refusal}: effective sizing accessor unavailable') from error
    if (type(sizing) is not tuple or len(sizing) != 2
            or any(type(value) is not int for value in sizing)
            or sizing != (20 * 1024**2, 20 * 1024**2)):
        raise RuntimeError(f'{refusal}: unpriced effective large-segment/nonsplit sizing')

    def segment(size):
        if not size:
            return 0
        size = ((size + 511) // 512) * 512
        if size <= 1024**2:
            return 2 * 1024**2
        if size < 10 * 1024**2:
            return 20 * 1024**2
        return ((size + 2 * 1024**2 - 1) // (2 * 1024**2)) * (2 * 1024**2)

    total = 0
    counts = {}
    for live in eligible:
        elements = live.numel()
        # A contiguous bool mask's full reduction has one output. Reduce.cuh
        # bounds its global partials by the input count and uses one int
        # semaphore. Split 32-bit iterators may allocate scratch repeatedly;
        # charge each possible slice separately, plus its scalar accumulator.
        slice_count = max(1, (elements + (2**31 - 2)) // (2**31 - 1))
        slices = 1 << (slice_count - 1).bit_length()
        total += segment(elements * live.element_size()) + segment(elements)
        total += slices * (segment(min(elements, 2**31 - 1)) + segment(4))
        total += 2 * segment(1)  # verdict plus possible reduction accumulator
        counts[live.device] = counts.get(live.device, 0) + 1
    # One stacked bool allocation per device, beside all original verdicts.
    return total + sum(segment(count) for count in counts.values())


@contextmanager
def _parallel_projected_checks(units, *, weights, model_path, source,
                               resource_check, source_authentication,
                               release_source_pages, preparation_max_bytes, cancel):
    """Four finite credits on the existing read pool; no resident weight cache."""
    from collections import deque
    from concurrent.futures import CancelledError, TimeoutError, wait
    import threading
    import torch
    from . import layer_streaming
    from .memory_management import reserve_allocation

    if (type(preparation_max_bytes) is not int or preparation_max_bytes <= 0
            or not callable(resource_check) or source_authentication is None):
        raise RuntimeError('parallel projected preparation requires finite bytes, guard and source owner')
    if layer_streaming.layer_read_threads() != 2:
        raise RuntimeError('parallel projected preparation requires the shared two-thread read pool')
    rows = list(units.items())
    sizes = [weights[n].numel()*weights[n].element_size() for n,_u in rows]
    if any(size > preparation_max_bytes for size in sizes):
        raise RuntimeError('one projected unit exceeds the private preparation byte cap')
    pin_bound = min(preparation_max_bytes, sum(sorted(sizes, reverse=True)[:4]))
    gpu_bound = _projected_cuda_reservation([weights[n] for n, _u in rows])
    reserve_allocation(resource_check, 'before_parallel_projected_preparation',
                       cpu_bytes=pin_bound, device_bytes=gpu_bound)
    pool = layer_streaming._layer_read_pool(2, allow_resize=False)
    pending, inflight, futures, checks = deque(), deque(), [], []
    stop = threading.Event()
    devices = set()
    index = held_bytes = 0
    succeeded = False
    def cancelled():
        return stop.is_set() or (cancel is not None and cancel.is_set())
    def require_running():
        if cancelled():
            raise CancelledError('projected preparation cancelled')
    def admit():
        nonlocal index, held_bytes
        while index < len(rows) and len(pending)+len(inflight) < 4:
            name, unit = rows[index]
            live, size = weights[name], sizes[index]
            eligible = live.device.type == 'cuda' and _device_comparable(live.dtype)
            # Serial fallbacks never coexist with pending private staging.
            if not eligible and (pending or inflight):
                break
            if held_bytes + size > preparation_max_bytes:
                break
            resource_check(f'before_source_projection_check:{name}')
            if eligible:
                future = pool.submit(_prepare_device_projected_check, name, unit,
                    live_shape=tuple(live.shape), live_dtype=live.dtype,
                    model_path=model_path, source=source,
                    release_source_pages=release_source_pages,
                    source_authentication=source_authentication, cancelled=cancelled)
                futures.append(future)
            else:
                future = None
            pending.append((name, unit, future, size))
            held_bytes += size
            index += 1
            if not eligible:
                break
    def reap():
        nonlocal held_bytes
        while inflight and inflight[0][2].query():
            check, staged, event, size = inflight.popleft()
            check.pinned = None
            held_bytes -= size
    try:
        while index < len(rows) or pending:
            require_running()
            reap()
            admit()
            if not pending:
                # Event polling grants no progress and never reads a verdict.
                stop.wait(.001)
                continue
            name, unit, future, size = pending[0]
            if future is None:
                check = _start_projected_unit_check(name, unit, live=weights[name],
                    model_path=model_path, source=source,
                    release_source_pages=release_source_pages,
                    source_authentication=source_authentication)
            else:
                while True:
                    require_running()
                    # A launch completed during this wait frees its credit
                    # here, not at the next loop top: the readers must not
                    # idle while the ordered head stages.
                    reap()
                    admit()
                    try:
                        check = future.result(timeout=.05)
                        break
                    except TimeoutError:
                        continue
                require_running()
            if check.pinned is not None:
                live = weights[name]
                # Register the device BEFORE a partially failing H2D/compare.
                devices.add(live.device)
                staged = _launch_prepared_projected_check(check, live)
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(live.device))
                inflight.append((check, staged, event, size))
                staged = None
            else:
                held_bytes -= size
            pending.popleft()
            checks.append(check)
            resource_check(f'after_source_projection_check:{name}')
        yield checks
        succeeded = True
    finally:
        stop.set()
        for future in futures:
            future.cancel()
        # CPU source aliases may outlive a failed/abandoned foreground future.
        wait(futures)
        if not succeeded:
            for device in devices:
                torch.cuda.synchronize(device)
        else:
            for check, staged, event, size in inflight:
                if not event.query():
                    event.synchronize()
        # Only a proven completion fence permits dropping these owners. If a
        # fence fails, the traceback retains the lists and their bounded data.
        for future in futures:
            if not future.cancelled() and future.exception() is None:
                future.result().pinned = None
        for check, staged, event, size in inflight:
            check.pinned = None
        pending.clear(); inflight.clear(); futures.clear()


def _settle_projected_unit_checks(checks) -> list:
    """Each check's mismatch description, or ``None``: one sync per device."""
    import torch

    by_device: dict = {}
    for index, check in enumerate(checks):
        if check.differs is None:
            by_device.setdefault(check.flag.device, []).append(index)
    for indices in by_device.values():
        flags = torch.stack([checks[i].flag for i in indices]).tolist()
        for i, differs in zip(indices, flags):
            checks[i].differs = bool(differs)
            checks[i].flag = None
    return [check.description if check.differs else None for check in checks]


def _read_projected_unit(name, unit, *, model_path, source, release_source_pages=False,
                         source_authentication=None):
    """Return a whole mapped weight and its page release callback."""
    try:
        if release_source_pages:
            # The declared shard, stat and advice alike, as the layer gather
            # does (layer_streaming ``source_stats``): under a residency map
            # the read goes through the same staged opener, the declared file
            # supplies the header and any span no staged range covers, and
            # advising a payload span the stage served drops nothing (PQ #1529).
            path = Path(model_path)/source['tensors'][unit['source_tensor']]
            source_stat = (path.stat() if source_authentication is None
                           else source_authentication.file_stat(path))
        weight = source_unit_weight(model_path, source, unit,
            **({'source_authentication': source_authentication} if source_authentication is not None else {}))
    except ExpertProjectionError as exc:
        raise RuntimeError(
            f"Capture cannot read the producer's source tensor for "
            f"{name}: {exc} (PrismaQuant #183).") from exc

    def release():
        if release_source_pages:
            from .layer_streaming import _advise_consumed_safetensors_pages
            _advise_consumed_safetensors_pages(
                str(path), [unit['source_tensor']], source_stat, source_authentication)
    return weight, release


def checked_projected_units(bound, *, weights, model_path, source,
                             measured=None, resource_check=None,
                             release_source_pages=False, source_authentication=None,
                             parallel_preparation=False, preparation_max_bytes=None,
                             cancel=None) -> dict[str, dict]:
    """Compare the selected live weights and collect the device results once per device."""
    units = _measured_projected_units(bound, measured)
    if parallel_preparation:
        with _parallel_projected_checks(units, weights=weights,
                model_path=model_path, source=source, resource_check=resource_check,
                source_authentication=source_authentication,
                release_source_pages=release_source_pages,
                preparation_max_bytes=preparation_max_bytes, cancel=cancel) as checks:
            outcomes = _settle_projected_unit_checks(checks)
    else:
        checks = []
        for name, unit in units.items():
            if resource_check is not None:
                resource_check(f'before_source_projection_check:{name}')
            checks.append(_start_projected_unit_check(
                name, unit, live=weights[name], model_path=model_path, source=source,
                release_source_pages=release_source_pages,
                source_authentication=source_authentication))
            if resource_check is not None:
                resource_check(f'after_source_projection_check:{name}')
        outcomes = _settle_projected_unit_checks(checks)
    projected: dict[str, dict] = {}
    mismatched: list[str] = []
    for (name, unit), mismatch in zip(units.items(), outcomes, strict=True):
        if mismatch is None:
            projected[name] = unit
        else:
            mismatched.append(mismatch)
    if mismatched:
        raise RuntimeError(PROJECTED_BYTES_REFUSAL.format(units=", ".join(mismatched)))
    return projected
