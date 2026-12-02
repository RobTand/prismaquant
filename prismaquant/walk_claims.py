"""Named tensors and the rules that claim them during a model walk."""
from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable

import torch

DISPOSITIONS = ("decide", "pin", "exclude")


@dataclasses.dataclass(frozen=True)
class WalkNode:
    """One named parameter or buffer from the module tree (root A)."""

    name: str
    kind: str                       # "parameter" | "buffer"
    persistent: bool                # False only for non-persistent buffers
    shape: tuple[int, ...]
    dtype: str
    stored_bytes: int               # LOGICAL-TOTAL bytes of the whole tensor;
                                    # per-device readings go through
                                    # per_device_bytes(total, degree, policy)
    owner_module: str               # qualified name of the owning module
    module_class: str               # class name of the owning module
    module_class_mro: tuple[str, ...]  # class names, most-derived first
    aliases: tuple[str, ...]        # every OTHER name sharing this storage

    def to_json_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["shape"] = list(self.shape)
        d["module_class_mro"] = list(self.module_class_mro)
        d["aliases"] = list(self.aliases)
        return d


@dataclasses.dataclass(frozen=True)
class ClaimRule:
    """One declarative claim: the first rule that matches a node claims it.

    Every populated matcher must hold for the rule to match. `module_class`
    matches anywhere in the owning module's MRO, so `"Linear"` claims
    subclasses too. `predicate` exists for policies a pattern cannot express
    (a profile's `is_pinned_name`); it receives the :class:`WalkNode`.
    """

    disposition: str
    reason: str
    name_regex: str | None = None
    leaf: str | None = None          # last dotted component of the node name
    module_class: str | None = None  # class name anywhere in the owner's MRO
    kind: str | None = None          # "parameter" | "buffer"
    persistent: bool | None = None   # match only (non-)persistent nodes
    max_ndim: int | None = None
    min_ndim: int | None = None
    floating: bool | None = None     # match only (non-)floating dtypes
    predicate: Callable[[WalkNode], bool] | None = None

    def __post_init__(self):
        if self.disposition not in DISPOSITIONS:
            raise ValueError(
                f"disposition must be one of {DISPOSITIONS}, "
                f"got {self.disposition!r}")
        if not self.reason:
            raise ValueError("a ClaimRule must carry a reason")

    def matches(self, node: WalkNode) -> bool:
        if self.name_regex is not None and not re.search(
                self.name_regex, node.name):
            return False
        if self.leaf is not None and node.name.rsplit(".", 1)[-1] != self.leaf:
            return False
        if (self.module_class is not None
                and self.module_class not in node.module_class_mro):
            return False
        if self.kind is not None and node.kind != self.kind:
            return False
        if self.persistent is not None and node.persistent is not self.persistent:
            return False
        ndim = len(node.shape)
        if self.max_ndim is not None and ndim > self.max_ndim:
            return False
        if self.min_ndim is not None and ndim < self.min_ndim:
            return False
        if self.floating is not None:
            if _dtype_is_floating(node.dtype) is not self.floating:
                return False
        if self.predicate is not None and not self.predicate(node):
            return False
        return True


def _dtype_is_floating(dtype_str: str) -> bool:
    dtype = getattr(torch, dtype_str.removeprefix("torch."), None)
    return isinstance(dtype, torch.dtype) and (
        dtype.is_floating_point or dtype.is_complex)
