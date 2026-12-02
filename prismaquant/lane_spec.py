"""`LaneSpec` — one lane-uniform ship gate across native / Tessera / GGUF.

Re-vet **R16** (`docs/audits/architecture_re-vet_2026-07-30.md`), which closes
the measurement half of debt **D26**.

**The asymmetry was wiring, not capability.** `validate_quantized_model.py` is
already runtime-agnostic — it drives an OpenAI-compatible endpoint over HTTP
(`--base-url`, `--model-name`) and knows nothing about compressed-tensors;
`grep 'gguf\\|nvfp4_cb'` across every `validate_*.py` returns zero hits. What
was missing is a *declaration* of what each lane's serve command, endpoint,
gate set and KL evaluator are, so "the bar" is defined once instead of being
native's bar by default and nothing elsewhere.

Same idiom as `serving_profile_specs/`: JSON declarations plus a dataclass with
`from_dict`, so a new lane is a data file rather than a branch.

**Gates are ADVISORY *to the build run*, and BLOCKING at publication.**
Nothing in this module fails a pipeline run — `LaneSpec.advisory_gates` is
`True` for every lane and a test pins it, so a future flip is a deliberate
edit rather than a drift. What makes a gate more than a printed sentence is
its `shipcard_slot`: the build lane OPENS the slot, the serve lane FILLS it,
and `tools/publish_artifact.py` refuses an artifact whose slots are not
closed. Whether gates should also fail the *run* is R16's open half, deferred
to Robert.

**So a gate with no slot is enforced by nothing**, and until 2026-09-03 that
was indistinguishable from a gate someone had simply not filled in.
`LaneGate.from_dict` now refuses a null `shipcard_slot` that carries no
`unrecorded_reason`, and `LaneSpec.wired_architectures` / `producer_tools` /
`campaign_tools` put the lane's architecture roster and its external
build-tool dependencies in the same declaration instead of in a test constant
and a bash loop. `campaign_tools` (PrismaQuant #1587) is the second roster:
dependencies the campaign shells out to that the export arm does not call --
the producer's expert projection -- so the arm's ``unsupported`` report stays
truthful while the dependency stays named and checked. The chain a
reader should be able to follow is: gate declared here -> slot opened by
`prismaquant.lane_shipcard` in the lane's driver arm -> refused by
`publish_artifact`. Where any link is missing, the gate is a confession log
(RobTand/prismaquant#119, principle 9).
"""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Sequence

from .lane_declarations import (
    SCHEMA, LaneActivationContract, LaneCampaignTool, LaneEndpoint, LaneFormatFamily,
    LaneGate, LaneKLEvaluator, LaneProducerTool, LaneSpec, declared_lane_specs,
    sole_lane_provider,
)

_SPEC_DIR = Path(__file__).resolve().parent / "lane_specs"


def lane_spec_names() -> tuple[str, ...]:
    return tuple(sorted(p.stem for p in _SPEC_DIR.glob("*.json")))


@lru_cache(maxsize=None)
def load_lane_spec(lane_id: str) -> LaneSpec:
    path = _SPEC_DIR / f"{lane_id}.json"
    if not path.is_file():
        raise KeyError(
            f"unknown lane {lane_id!r}; known lanes: {lane_spec_names()}")
    return LaneSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))


def lane_spec_for_container(export_container: str) -> LaneSpec:
    """The lane declaration for an `EXPORT_CONTAINER` value."""
    want = str(export_container).strip()
    for name in lane_spec_names():
        spec = load_lane_spec(name)
        if spec.export_container == want:
            return spec
    raise KeyError(
        f"no lane spec declares export_container={want!r}; "
        f"known: {[load_lane_spec(n).export_container for n in lane_spec_names()]}"
    )


def all_lane_specs() -> tuple[LaneSpec, ...]:
    return tuple(load_lane_spec(name) for name in lane_spec_names())


# --------------------------------------------------------------------------
# Lane plugins and format families (decoupling step 6, PQ #1550).
#
# Core reaches a lane's code through ONE seam: the lane spec names a plugin
# module, and core looks hooks up on it by name. Core never imports a lane
# module, so a fourth lane is a data file plus a plugin module.
#
# The registry below reads the spec files itself rather than through
# ``load_lane_spec``: it is consulted on the render hot path and cached for
# the process, and a test that substitutes ``load_lane_spec`` for one lane
# must not leave a process-wide family table built from its substitute.
# --------------------------------------------------------------------------


@lru_cache(maxsize=None)
def format_families() -> tuple[LaneFormatFamily, ...]:
    """Every format family a lane declares, in lane-id order."""
    families = tuple(f for spec in declared_lane_specs()
                     for f in spec.format_families)
    seen: dict[str, str] = {}
    for family in families:
        for prefix, owner in seen.items():
            if (family.name_prefix.startswith(prefix)
                    or prefix.startswith(family.name_prefix)):
                raise ValueError(
                    f"format family {family.id!r} (prefix "
                    f"{family.name_prefix!r}) overlaps {owner!r} (prefix "
                    f"{prefix!r}); one name must have one owner")
        seen[family.name_prefix] = family.id
    return families


def format_family_for_name(name: object) -> LaneFormatFamily | None:
    """The lane format family that claims ``name``, without importing it."""
    for family in format_families():
        if family.claims(name):
            return family
    return None


def format_family_by_id(family_id: str) -> LaneFormatFamily:
    for family in format_families():
        if family.id == family_id:
            return family
    raise KeyError(f"no lane declares format family {family_id!r}")


def lane_plugin(lane_id: str):
    """The lane's plugin module, imported on first use, or ``None``."""
    for spec in declared_lane_specs():
        if spec.id == lane_id:
            return None if spec.plugin is None else import_module(spec.plugin)
    raise KeyError(f"unknown lane {lane_id!r}; known lanes: {lane_spec_names()}")


def family_hook(family: LaneFormatFamily, name: str):
    """Hook ``name`` on the plugin of the lane that owns ``family``.

    A declared family whose plugin lacks the hook is a defect in the lane,
    not an absence to route around, so this raises.
    """
    plugin = lane_plugin(family.lane)
    hook = None if plugin is None else getattr(plugin, name, None)
    if hook is None:
        raise LookupError(
            f"lane {family.lane!r} declares format family {family.id!r} but "
            f"its plugin provides no {name!r} hook")
    return hook


def weight_format_name(name: str) -> str:
    """Resolve a candidate to the name that owns its weight render."""
    if "@" not in name:
        return name
    family = format_family_for_name(name)
    return name if family is None else family_hook(family, "weight_format_name")(name)


def lane_hooks(name: str) -> tuple[tuple[str, Any], ...]:
    """``(lane id, hook)`` for every lane plugin that provides ``name``.

    Imports every declared plugin. Plugins keep their module import free of
    lane dependencies, so this costs a stock run nothing it did not already
    pay.
    """
    found = []
    for spec in declared_lane_specs():
        if spec.plugin is None:
            continue
        hook = getattr(import_module(spec.plugin), name, None)
        if hook is not None:
            found.append((spec.id, hook))
    return tuple(found)


def single_lane_hook(name: str):
    """The one lane hook ``name``, or ``None`` when no lane provides it.

    For a question only one lane may answer per process (the pinned serving
    runtime, the fused-module licence). Two providers is a refusal: picking
    one would be a guess about which lane the caller meant.
    """
    found = sole_lane_provider(name, lane_hooks(name))
    return found[1] if found else None


def single_lane_plugin(name: str):
    """The plugin of the one lane that provides hook ``name``, or ``None``.

    For a lane that owns a group of related hooks (a pin, its loader and its
    error type), so the caller reads all of them off one plugin.
    """
    found = sole_lane_provider(name, lane_hooks(name))
    return lane_plugin(found[0]) if found else None


def rate_axis_lanes() -> tuple[LaneSpec, ...]:
    """Every lane that declares a rate-axis format family."""
    return tuple(spec for spec in declared_lane_specs()
                 if any(family.rate_axis for family in spec.format_families))


def layer_config_meta_prefixes() -> tuple[str, ...]:
    """Every lane's ``layer_config`` metadata key prefixes."""
    return tuple(prefix for spec in declared_lane_specs()
                 for prefix in spec.layer_config_meta_prefixes)


def lane_gate_report(spec: LaneSpec, shipcard: Mapping[str, Any] | None = None
                     ) -> list[dict[str, Any]]:
    """Advisory status of every declared gate against a shipcard payload.

    Returns one row per gate: `{gate, runner, shipcard_slot, filled,
    advisory}`. Nothing here refuses — `python -m prismaquant.shipcard_cli verify` is the
    refusal, and this is the lane-uniform view of what it will refuse on.
    """
    slots: Mapping[str, Any] = {}
    if shipcard:
        slots = shipcard.get("slots", {}) or {}
    rows: list[dict[str, Any]] = []
    for gate in spec.gates:
        filled = (
            gate.shipcard_slot is not None
            and slots.get(gate.shipcard_slot) is not None
        )
        rows.append({
            "gate": gate.id,
            "runner": gate.runner,
            "shipcard_slot": gate.shipcard_slot,
            "filled": bool(filled),
            "recorded": bool(gate.recorded),
            "unrecorded_reason": gate.unrecorded_reason or None,
            "advisory": bool(spec.advisory_gates),
        })
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Show a lane's declared ship gate")
    p.add_argument("--lane", default=None, help="lane id (default: all)")
    p.add_argument("--export-container", default=None)
    p.add_argument("--shipcard", default=None,
                   help="shipcard.json to report gate fill against")
    args = p.parse_args(argv)

    if args.export_container:
        specs = (lane_spec_for_container(args.export_container),)
    elif args.lane:
        specs = (load_lane_spec(args.lane),)
    else:
        specs = all_lane_specs()

    card = None
    if args.shipcard:
        card = json.loads(Path(args.shipcard).read_text(encoding="utf-8"))

    for spec in specs:
        print(f"[lane] {spec.id}: container={spec.export_container} "
              f"runtime={spec.runtime} endpoint={spec.endpoint.kind} "
              f"kl={spec.kl_evaluator.kind} "
              f"gates={'ADVISORY' if spec.advisory_gates else 'BLOCKING'}")
        for row in lane_gate_report(spec, card):
            if not row["recorded"]:
                state = "UNRECORDED (advisory by declaration)"
            else:
                state = "filled" if row["filled"] else "UNFILLED"
            print(f"    {row['gate']:<28} {row['runner']:<44} "
                  f"{row['shipcard_slot'] or '-':<20} {state}")
            if row["unrecorded_reason"]:
                print(f"        reason: {row['unrecorded_reason']}")
        for tool in spec.producer_tools:
            print(f"    [producer tool] ${{{tool.repo_env}}}/{tool.path} "
                  f"stability={tool.stability}"
                  + (f" tracking={tool.tracking_issue}"
                     if tool.tracking_issue else ""))
        for tool in spec.campaign_tools:
            print(f"    [campaign tool] python -m {tool.module} "
                  f"output_schema={tool.output_schema}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
