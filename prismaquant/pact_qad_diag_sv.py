"""Tune existing Tessera output-row scales on a frozen QAD student."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import wraps
from math import prod
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize

from .contract_checks import Contract
from .digests import bytes_sha256hex, file_sha256hex
from .pact_checkpoint_files import tensor_parts

CHECK = Contract(prefix="QAD refused: ")
require = CHECK.require
DIAG_SV_MIN_FP16 = 2.0 ** -14
DIAG_SV_MAX_FP16 = 65504.0


def load_diag_sv_codec():
    try:
        from tessera.diag_sv_wire import read_wire_diag_sv, rewrite_wire_diag_sv
    except ImportError as exc:
        raise CHECK.exception("tune_diag_sv requires tessera.diag_sv_wire (RobTand/tessera#3193)") from exc
    return read_wire_diag_sv, rewrite_wire_diag_sv


def _has_channel_release(blob: bytes) -> bool:
    from tessera.container import parse_head
    from tessera.manifest import ScalePlaneKind
    from tessera.planes import PlaneKind

    manifest = parse_head(blob).manifest
    plane = manifest.plane(PlaneKind.RELEASE)
    return manifest.scale_plane.kind is ScalePlaneKind.CHANNEL and plane is not None and plane.element_count > 0


def wire_members(root, modules, mapping, *, only=None):
    """Match each frame member to its manifest role in producer order."""
    from safetensors import safe_open
    from tessera.fused_frame import parse_fused

    for owner, module in modules.items():
        groups = defaultdict(list)
        for index, role in enumerate(module["roles"]):
            groups[role.get("wire", owner + ".wire_bytes")].append((index, role))
        for wire, roles in groups.items():
            if only is not None and wire not in only:
                continue
            with safe_open(root / mapping[wire], framework="pt") as shard:
                frame = parse_fused(shard.get_tensor(wire).numpy().tobytes())
            for j, ((index, role), member) in enumerate(zip(roles, frame, strict=True)):
                require((member.name, member.rows) == (role["role"], role["rows"]), f"role differs at {wire}")
                yield owner, index, wire, j, role, member


def source_position(role):
    spec = role.get("source_slice")
    if spec is not None:
        require(spec["expert"] == role["expert"], "expert source mismatch")
    rows = role["rows"] - role.get("padding_rows", 0)
    require(0 < rows <= role["rows"], "invalid role padding")
    return role.get("source_tensor", role["tensor"]), rows, role.get("row_offset", 0), spec


def row_view(weight, rows, offset, spec):
    """Use the same source coordinates for weights and compact row indices."""
    if weight.ndim == 3:
        require(spec is not None, "missing expert slice")
        weight = weight[spec["expert"]]
        if spec["transpose"]:
            weight = weight.T
        half = weight.size(0) // 2
        weight = weight[{"first_half": slice(half), "second_half": slice(half, None),
                         "even": slice(None, None, 2), "odd": slice(1, None, 2), "whole": slice(None)}[spec["selector"]]]
    return weight.narrow(0, offset, rows)


@dataclass(frozen=True, eq=False)
class DiagSvSlot:
    owner: str
    role_index: int
    wire_key: str
    member_index: int
    member_name: str
    member_rows: int
    param_key: str
    orig_rows: int
    row_offset: int
    source_slice: dict | None
    old_sv: Tensor


def collect_diag_sv_slots(root, modules, mapping, *, codec_fns=None) -> tuple[list[DiagSvSlot], int]:
    read, _ = codec_fns or load_diag_sv_codec()
    slots, skipped = [], 0
    for owner, index, wire, j, role, member in wire_members(root, modules, mapping):
        blob = member.blob
        sv = None if blob.startswith(b"MCW1") or _has_channel_release(blob) else read(blob)
        if sv is None:
            skipped += 1
            continue
        require(sv.device.type == "cpu" and sv.dtype == torch.float16 and sv.shape == (member.rows,)
                and torch.isfinite(sv).all() and (sv > 0).all(), f"invalid DIAG_SV at {wire}")
        slots.append(DiagSvSlot(owner, index, wire, j, member.name, member.rows, *source_position(role), sv.clone()))
    return slots, skipped


class _RowScaleParam(nn.Module):
    def __init__(self, weight, group):
        super().__init__()
        self.active = nn.ParameterList(p for _, p in group)
        transposes = {bool(s.source_slice and s.source_slice["transpose"]) for s, _ in group}
        require(len(transposes) == 1, "inconsistent expert axes")
        shape = list(weight.shape)
        shape[-2 if transposes.pop() else -1] = 1
        self.shape = shape
        rows = torch.arange(prod(shape)).view(shape)
        indices = torch.cat([row_view(rows, s.orig_rows, s.row_offset, s.source_slice).flatten() for s, _ in group])
        require(indices.unique().numel() == indices.numel(), "overlapping DIAG_SV rows")
        self.indices = indices.to(weight.device)

    def forward(self, weight):
        factors = torch.cat(tuple(self.active))
        scale = factors.new_ones(prod(self.shape)).scatter(0, self.indices, factors)
        return weight * scale.view(self.shape).to(weight.dtype)


def _cache_module_forward(stack: ExitStack, module: nn.Module) -> None:
    """Reuse each 3-D parametrized expert tensor across routed accesses in one forward call."""
    had_own = "forward" in module.__dict__
    previous = module.__dict__.get("forward")
    original = module.forward

    @wraps(original)
    def cached_forward(*args, **kwargs):
        with parametrize.cached():
            return original(*args, **kwargs)

    module.forward = cached_forward
    if had_own:
        stack.callback(setattr, module, "forward", previous)
    else:
        stack.callback(delattr, module, "forward")


class DiagSvController:
    """Keep FP32 optimizer state separate from the factors used by autograd."""
    def __init__(self, slots, device="cpu"):
        self.slots = slots
        self.old = [s.old_sv[:s.orig_rows].to(device=device, dtype=torch.float32) for s in slots]
        self.masters = [nn.Parameter(torch.ones_like(x)) for x in self.old]
        self.active = [nn.Parameter(torch.ones_like(x)) for x in self.old]
        self.quantized = {s: x.half() for s, x in zip(slots, self.old, strict=True)}

    @contextmanager
    def attached(self, model):
        groups = defaultdict(list)
        for slot, active in zip(self.slots, self.active, strict=True):
            groups[slot.param_key].append((slot, active))
        with ExitStack() as stack:
            packed = {}
            for key, group in groups.items():
                name, _, attr = key.rpartition(".")
                module = model.get_submodule(name)
                require(not parametrize.is_parametrized(module, attr), f"already parametrized at {key}")
                weight = getattr(module, attr)
                transform = _RowScaleParam(weight, group)
                parametrize.register_parametrization(module, attr, transform)
                stack.callback(parametrize.remove_parametrizations, module, attr, leave_parametrized=False)
                if weight.ndim == 3:
                    packed[id(module)] = module
            for module in packed.values():
                _cache_module_forward(stack, module)
            yield

    @torch.no_grad()
    def sync_from_masters(self):
        for slot, old, master, active in zip(self.slots, self.old, self.masters, self.active, strict=True):
            master.clamp_(DIAG_SV_MIN_FP16 / old, DIAG_SV_MAX_FP16 / old)
            words = (master * old).half()
            self.quantized[slot] = words
            active.copy_(words.float() / old)

    def new_sv(self, slot):
        result = slot.old_sv.clone()
        result[:slot.orig_rows].copy_(self.quantized[slot])
        return result


def write_tensor_span(span, data, key):
    path, start, end = span
    require(len(memoryview(data).cast("B")) == end - start, f"layout changed for {key}")
    Path(path).chmod(0o600)
    with open(path, "r+b") as handle:
        handle.seek(start)
        require(handle.write(data) == end - start, f"short write for {key}")


def rewrite_diag_sv_wires(root, manifest_doc, mapping, digests, tables, slots, new_svs, *,
                          codec_fns=None, retained_updates=()):
    """Replace changed members in staged shards and refresh only existing pins."""
    from tessera.fused_frame import pack_fused, parse_fused
    from tessera.shared_alphabet import hydrate_shared_alphabet
    from tessera.unit_codec import window_table_bytes

    read, rewrite = codec_fns or load_diag_sv_codec()
    changes = defaultdict(list)
    for slot, sv in zip(slots, new_svs, strict=True):
        if not torch.equal(slot.old_sv, sv):
            changes[slot.wire_key].append((slot, sv))
    require(not changes or "vocab_swap" not in manifest_doc, "cannot change a vocab_swap checkpoint")
    updates, changed, dirty = {}, 0, False
    for key, (_, span) in tensor_parts(root, mapping, changes, {}).items():
        path, start, end = span
        with open(path, "rb") as handle:
            handle.seek(start)
            raw = handle.read(end - start)
        require(bytes_sha256hex(raw) == digests[key], f"wire changed before rewrite at {key}")
        members = [(m.name, m.rows, m.blob) for m in parse_fused(raw)]
        for slot, sv in changes[key]:
            name, rows, blob = members[slot.member_index]
            require((name, rows) == (slot.member_name, slot.member_rows), f"wrong DIAG_SV member at {key}")
            updated = rewrite(blob, sv)
            require(len(updated) == len(blob) and torch.equal(read(updated), sv), f"invalid DIAG_SV rewrite at {key}")
            members[slot.member_index] = name, rows, updated
            role = manifest_doc["modules"][slot.owner]["roles"][slot.role_index]
            if "cached_blob_sha256" in role:
                role["cached_blob_sha256"] = bytes_sha256hex(hydrate_shared_alphabet(updated, tables, window_table_bytes))
                dirty = True
            changed += 1
        frame = pack_fused(members)
        require(len(frame) == len(raw), f"wire length changed at {key}")
        write_tensor_span(span, frame, key)
        updates[key] = bytes_sha256hex(frame)

    if updates:
        files = {mapping[key] for key in updates.keys() | set(retained_updates)}
        hashes = {}
        for section in ("release", "export_partition"):
            pins = manifest_doc.get(section, {}).get("output_sha256")
            if isinstance(pins, dict):
                for name in files & pins.keys():
                    if name not in hashes:
                        hashes[name] = file_sha256hex(root / name)
                    pins[name] = hashes[name]
                    dirty = True
    return updates, changed, dirty
