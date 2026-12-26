"""Tune row scales on a frozen QAD student."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import wraps
from itertools import chain
from math import prod
from operator import itemgetter
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize

from .contract_checks import Contract

CHECK = Contract(prefix="QAD refused: ")
require = CHECK.require
DIAG_SV_MIN_FP16 = 2.0 ** -14
DIAG_SV_MAX_FP16 = 65504.0


def load_diag_sv_codec():
    raise CHECK.exception("the DIAG_SV checkpoint codec is retired")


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
