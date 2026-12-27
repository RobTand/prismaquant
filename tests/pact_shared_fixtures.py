"""Synthetic rate menus for allocator tests. These grant no serving qualification."""
from dataclasses import dataclass, field
import re

import pytest

from prismaquant import allocator_solver, format_registry as fr


@dataclass(frozen=True)
class FusedModuleLicence:
    fields: dict = field(default_factory=lambda: dict(
        family="shared", body="shared", columns="shared", structure="shared",
        grid="shared", plane="shared", rows="per_member", q256="per_member"))
    schema: str = "fixture.fused_module.v1"
    sidecar_q256: str = "int_or_per_role_list"
    mixed_rung_receipt: bool = False

    def licence_for(self, key):
        if key not in self.fields:
            raise ValueError(f"fixture publishes no licence for {key}")
        return self.fields[key]

    def shared_fields(self):
        return {key for key, value in self.fields.items() if value == "shared"}

    def is_per_member(self, key):
        return self.licence_for(key) == "per_member"


@pytest.fixture
def synthetic_rate_lane(monkeypatch):
    """Only PQ fixture names use the test licence. Stock formats stay independent."""
    def family(fmt):
        match = re.fullmatch(r"(PQ_\w+)_[RG]\d+", fmt)
        return match[1] if match else fmt

    def signature(fmt, shared, *, structure=None):
        name, _, rate = fmt.rpartition("_R")
        if not rate.isdigit():
            return None
        body = "alternate" if name == "PQ_FP4" and rate == "850" else "base"
        values = dict(family=name, body=body, grid=name, plane="fixed", q256=rate)
        return tuple((key, value) for key, value in values.items() if key in shared)

    def install(name, synthetic):
        stock = getattr(fr, name)

        def dispatch(fmt, *args, **kwargs):
            hook = synthetic if isinstance(fmt, str) and fmt.startswith("PQ_") else stock
            return hook(fmt, *args, **kwargs)

        monkeypatch.setattr(fr, name, dispatch)

    install("promotion_class_for", family)
    install("is_whole_group_option", lambda fmt: fmt.rpartition("_G")[2].isdigit())
    install("fused_signature_for", signature)
    install("whole_group_option_namer", lambda name: lambda i: f"{name}_G{i}")
    monkeypatch.setattr(allocator_solver, "lane_fused_module_fields",
                        lambda: (("family", "body", "grid", "plane"), ("columns", "rows", "structure"), "q256"))
