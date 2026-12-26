"""Preflight for the ``EXPORT_CONTAINER=tessera`` arm of ``run-pipeline.sh``.

The Tessera container is the third sanctioned lane (Rob, 2026-09-02:
compressed-tensors, GGUF, Tessera).  This module is the gate the arm runs
before it spends a single GPU-hour, and it is deliberately the same shape as
the R6 lane preflight two hundred lines above it in the driver: refuse up
front, against a machine-readable table, naming what has to change.

**PrismaQuant does not vendor the Tessera exporter.**  The boundary between
the two repositories crosses at exactly two objects -- the immutable pin
(``tessera_runtime/tessera_serving_runtime_pin.json``) and the contract the
plugin packages (``tessera/serving/runtime_contract.json``) -- and the lane
spec's established pattern for everything else is to NAME a Tessera-repository
tool rather than copy it (``lane_specs/tessera.json`` already names the serve
script and the route census that way).  The arm follows it: the layer_config
to plan translation is PrismaQuant's own ``prismaquant.tessera_plan_writer``
(#1587 -- the spelling and the charged-bits accounting are the producer's
records, so the translation lives on this side of the boundary) and the
encode is Tessera's supported ``python -m tessera.export_serving``
(RobTand/tessera#687).  Copying the encode here would make this repository
the second place a wire recipe lives, which is the failure mode principle
14 exists to prevent.

**Independent fail-closed gates, before encoding.**

1. :func:`require_release_pin` -- the INSTALLED Tessera must be the exact
   pinned one: the pin's commit and the SHA-256 of the packaged
   ``runtime_contract.json`` the run actually imports.  Since 2026-09-04 that
   is what immutability rests on -- Rob retired the release-tag requirement
   ("can we just pin prismaquant to latest version of tessera? then we won't
   have to keep cutting releases"), and a digest is a stronger claim than a
   tag because a tag can be moved and a stray tree cannot be hashed into
   agreement.  This refuses release exports regardless of whether development
   admission is enabled, and says so where an operator can act on it rather
   than as ``unknown export lane`` from a vocabulary check three layers up.
2. :func:`require_executes_derived_from_contract` -- principle 14.  The lane
   spec's ``served_activation_quantization.executes`` states what the serving
   runtime EXECUTES, so it is DERIVED from the ``formats[]`` table the runtime
   publishes and any disagreement refuses.  Two of our own spec files once
   disagreed about one runtime; the runtime was never ambiguous.
3. :func:`require_declared_structure` -- the checkpoint's structural class
   must be declared by the packaged contract. This is a coarse preflight,
   not permission to treat every unit of an MoE checkpoint as an expert.
4. :func:`require_producer_tools` -- every external tool the lane DECLARES it
   shells out to must exist under the env var the declaration names.  This was
   a hardcoded ``for`` loop over two paths in ``run-pipeline.sh``; it is now
   read from ``lane_specs/tessera.json``'s ``producer_tools``, which also
   carries each tool's stability and its tracking issue, so a shipping lane's
   dependency on a script with no stability promise is a value a reader and a
   gate can both see (RobTand/prismaquant#119).
5. :func:`require_producer_repo_is_pinned` -- the checkout those tools come
   from must package a ``runtime_contract.json`` whose SHA-256 equals the
   pin's ``contract_sha256``. Gate 1 checks the installed runtime separately.
   This producer predicate checks contract bytes, not the checkout's Git
   commit, working tree or encoder source bytes.
6. :func:`require_serving_target` and :func:`require_assignment_scope` -- a
   scoped (v5 or later) contract
   needs an explicit runtime target. Before translation, every selected
   Tessera unit must retain the allocation's target and per-unit context,
   agree with the source header and profile topology, and resolve all regimes
   on that context. Legacy calls without scope retain their existing gates.
   This gate also RECORDS one thing it deliberately does not refuse: whether
   the routed-expert bytes come from the campaign's priced wires or are
   re-encoded from source (:data:`ROUTED_EXPERT_BYTES_KEY`, #222). Both lanes
   are sanctioned -- a carried producer projection is an unlock, not a
   requirement (#183, #220) -- but which one shipped is a fact about the
   artifact, so it is a field in the receipt rather than a difference a
   consumer has to infer.
7. :func:`require_priced_export_inputs` -- the inputs the allocation was
   PRICED under must be the inputs the exporter is handed
   (RobTand/prismaquant#193): an H-aware allocation needs its identity-matched
   Hessian capture, a weights-only allocation refuses a stray one, and a W4A4
   selection needs a static ``input_global_scale`` for every selected unit.
   Numbered seventh because it merged beside gate 5 on separate branches;
   ``preflight`` runs it after the assignment hash and before the scope walk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence
from dataclasses import replace

from .digests import (
    DIRECT_ASCII_INDENT2_LAX,
    DIRECT_ASCII_SPACED_LAX,
    IncrementalSha256,
    bytes_sha256hex,
    indent2_json_file_bytes,
    text_sha256hex,
)
from .joint_served_activation import PRICED_STATIC_SCALES_SCHEMA


#: ``config.json`` keys whose positive value means the checkpoint routes tokens
#: to experts.  Named rather than sniffed: every in-tree MoE architecture spells
#: the count with one of these (``num_experts`` on transformers-5 Qwen3-MoE,
#: ``n_routed_experts`` on DeepSeek-V4 and GLM, ``num_local_experts`` on
#: MiniMax/Mixtral-lineage configs), and an architecture that invents a fourth
#: spelling must be added here in the commit that declares its Tessera lane.
ROUTED_EXPERT_COUNT_KEYS = (
    "num_experts",
    "n_routed_experts",
    "num_local_experts",
    "num_routed_experts",
)

#: The structure id this repository uses for a checkpoint with routed experts.
#: It is one of ``lane_eligibility.STRUCTURES``; admission reads whether the
#: packaged contract declares it rather than inferring support from this id.
STRUCTURE_ROUTED_MOE = "routed_moe"
STRUCTURE_DENSE = "dense"


class TesseraExportLaneError(RuntimeError):
    """The Tessera export lane refuses this run.  Always actionable."""


def read_completion_build(build_path: str | Path, build_sha256: str):
    """Read the build anchor and bind the final check to its original allocation."""
    from functools import partial

    from .footprint import (
        enforce_whole_artifact_budget, whole_artifact_budget_from_assignment_payload,
    )
    from .layer_config import canonicalize_assignment

    raw = Path(build_path).read_bytes()
    if bytes_sha256hex(raw) != build_sha256:
        raise TesseraExportLaneError("Tessera build anchor changed after preflight")
    build = json.loads(raw)
    recipe = build.get("layer_config") if isinstance(build, dict) else None
    if not isinstance(recipe, str) or not recipe:
        raise TesseraExportLaneError("The Tessera build anchor must name the original allocation.")
    raw = Path(recipe).read_bytes()
    if bytes_sha256hex(raw) != build.get("layer_config_sha"):
        raise TesseraExportLaneError("The Tessera allocation changed after preflight.")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise TesseraExportLaneError("The Tessera allocation must be a JSON object.")
    where = "Tessera completion"
    if whole_artifact_budget_from_assignment_payload(payload, where=where) is None:
        return build, None
    return build, partial(
        enforce_whole_artifact_budget, assignment_payload=payload, where=where,
        assignment=canonicalize_assignment(payload),
    )


def export_setup(model_path: str | Path, plan: Mapping[str, Any]) -> dict:
    """Derive export work and census inputs without runtime qualification.

    This reads source headers and profile metadata. The exporter still owns
    construction, native-route, byte-integrity and serving checks.
    """
    from .export_partition import whole_layer_partitions
    from .model_profiles import detect_profile
    from .name_projection import NameProjection
    from .output_head import is_lm_head_name
    from .tessera_export_surface import tessera_surface
    from tessera import serving_parts
    from tessera.grammar import require_column_groups
    from .tessera_wire_plan import TESSERA_HALF

    source = Path(model_path).resolve()
    profile = detect_profile(str(source))
    if profile.structure_spec() is None:
        raise TesseraExportLaneError("export setup requires a known model profile")
    config = json.loads((source / "config.json").read_text())
    architectures = list(profile.declared_architectures())
    if not architectures:
        raise TesseraExportLaneError("export setup requires config architectures for the construction census")
    inventory = serving_parts.source_inventory(source)
    surface = tessera_surface()
    surface.validate_serving_plan(dict(plan))
    entries = {name: value for name, value in plan.items() if name != "schema"}
    glm = architectures == ["Glm5NextForConditionalGeneration"]
    selected = {name for name, value in entries.items()
                if is_lm_head_name(name, profile) or (glm and isinstance(value, dict))}
    _shards, dense, packed, routed = surface.quantizable(source, selected=selected)
    stacks = surface.expert_stacks(routed)
    packed_stacks = surface.packed_expert_stacks(packed)
    if set(stacks) & set(packed_stacks):
        raise TesseraExportLaneError("expert stack appears in both source layouts")
    stack_entries = {}
    for name, value in entries.items():
        if name in stacks or name in packed_stacks:
            if isinstance(value, dict):
                stack_entries[name] = value
        elif name not in dense and name not in routed:
            raise TesseraExportLaneError(f"{name}: unsupported module kind or absent source tensor")
        elif isinstance(value, dict):
            if name in routed:
                raise TesseraExportLaneError(f"{name}: routed units require a stack plan")
            grid = surface.grid_for_name(value["grid"])
            if surface.MOE_ROUTER.match(name) and name not in selected:
                raise TesseraExportLaneError(f"{name}: unsupported module kind for quantization: router")
            try:
                require_column_groups(dense[name][1], TESSERA_HALF)
                from .tessera_menu import tessera_shape_legal
                from .tessera_formats import tessera_family
                family = tessera_family(grid.name.removesuffix(f"x{grid.arity}"), grid.arity)
                legal, reason = tessera_shape_legal(family, value["q256"], dense[name])
            except (ValueError, surface.TesseraError) as exc:
                raise TesseraExportLaneError(f"{name}: unsupported shape {dense[name]}: {exc}") from exc
            if not legal:
                raise TesseraExportLaneError(f"{name}: unsupported shape {dense[name]}: {reason}")
    # The producer derives expert counts, orientations and canonical slices.
    projection = surface.project_expert_plan({**dense, **packed, **routed}, config, stack_entries)
    names = NameProjection(profile)
    units = []
    for kind, shapes in (("dense", dense), ("routed_moe", routed), ("packed_routed_moe", packed)):
        for name, shape in sorted(shapes.items()):
            units.append({"tensor": name, "shape": list(shape), "kind": kind,
                          "source_shard": inventory[name],
                          "recipe_unit": names.recipe_unit(names.checkpoint_to_live(
                              name, multimodal=name in selected).target)})
    partitions = whole_layer_partitions(inventory, serving_parts)
    from .lane_declarations import lane_spec_for_container
    lane = lane_spec_for_container("tessera")
    return {"schema": "prismaquant.tessera_export_setup.v1", "scope": "headers_and_profile_only",
            "profile": profile.name, "wired_architectures": sorted(lane.wired_architectures),
            "profile_wired": lane.wires(profile.name), "source_tensors": inventory,
            "units": units, "expert_projection": projection,
            "partition_count": len(partitions), "partitions": partitions,
            "construction_census": {"status": "not_run", "repo_env": "TESSERA_REPO",
                "architectures": architectures, "model": str(source),
                "argv": ["python3", "tools/tessera_construction_census.py", str(source),
                         "construction-census.json", "--device", "meta"]},
            "runtime_qualification": "not_run"}



# ---------------------------------------------------------------------------
# Gate 1 -- the release pin
# ---------------------------------------------------------------------------
def require_release_pin() -> None:
    """Refuse unless the INSTALLED Tessera is the exact pinned runtime.

    This is the same conjunct ``tessera_render.tessera_lane_admission`` ANDs
    into producer eligibility, called here so the driver's refusal and the
    allocator's refusal are the same fact rather than two.

    The name is historical: since 2026-09-04 the pin is a commit plus the
    packaged contract's SHA-256 rather than a release tag, because Rob retired
    the tag requirement ("we won't have to keep cutting releases"). What the
    gate asserts is unchanged in kind -- an exact, immutable, reviewed runtime
    -- and the digest is what makes it enforceable here.
    """
    from . import tessera_serving_runtime_pin as pin_module

    try:
        pin_module.require_pinned_tessera_runtime()
    except pin_module.TesseraServingRuntimePinError as exc:
        raise TesseraExportLaneError(
            f"the installed Tessera is not the pinned Tessera serving "
            f"runtime: {exc}\n"
            "  Until the two agree the release export lane is declared and "
            "gated but cannot build. Explicit development admission may "
            "allocate research artifacts; it does not satisfy this gate.\n"
            "  Either install Tessera at the pinned commit, or move the pin "
            "-- ONE reviewed commit editing "
            "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json's "
            "commit/version/contract_sha256 AND the three pinned constants "
            "in prismaquant/tessera_serving_runtime_pin.py, together."
        ) from None


# ---------------------------------------------------------------------------
# Gate 2 -- principle 14: `executes` is derived, never asserted
# ---------------------------------------------------------------------------
def packaged_contract_path() -> Path:
    """The contract Tessera's own plugin packages, as a real path."""
    from importlib.resources import as_file

    from . import tessera_render as tr

    with as_file(tr.tessera_serving_contract_path()) as path:
        return Path(path)


#: Whether a Tessera checkout's exporter takes the producer authority is read
#: by a stdlib-only module, so ``run-pipeline.sh`` can ask it by path without
#: importing this package (torch, transformers) to read one JSON block.
from .tessera_producer_interface import (  # noqa: E402  (re-exported)
    EXPORTER_DRIVER, PRODUCER_AUTHORITY_OPTION, ProducerInterfaceError,
    advertises_producer_authority, checkout_contract_path,
    producer_authority_argv,
)


def derive_executes(
    published_formats: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, ...]:
    """The activation-contract globs the packaged ``formats[]`` table implies.

    One glob per published family: its ``name_pattern`` with the rate
    placeholder ``{k}`` replaced by ``*``.  Sorted, so the derivation is a
    value and not an ordering accident.
    """
    if published_formats is None:
        from .lane_eligibility import load_published_formats

        published_formats = load_published_formats(
            contract_path=packaged_contract_path())
    if not published_formats:
        raise TesseraExportLaneError(
            "the packaged Tessera runtime contract publishes no formats[] "
            "rows, so nothing can be derived from it; an absent table is "
            "UNATTESTED, not a clean bill"
        )
    derived = set()
    for family, entry in published_formats.items():
        pattern = str(entry.get("name_pattern", ""))
        if "{k}" not in pattern:
            raise TesseraExportLaneError(
                f"the packaged contract's formats[] row for {family!r} "
                f"publishes name_pattern {pattern!r}, which carries no '{{k}}' "
                "rate placeholder; the executed-contract glob cannot be "
                "derived from it"
            )
        derived.add(pattern.replace("{k}", "*"))
    return tuple(sorted(derived))


def derive_executes_by_platform(
    contract_path_override=None,
) -> dict[str, dict[str, "str | None"]]:
    """What each declared platform executes, per family, from the contract.

    The per-family derivation above answers "what does this family's route
    run?" -- a property of the family, true wherever it is served. This one
    answers "is it served HERE?", which nothing about the family implies. Under
    a contract with no platform axis (lane schema v9 and earlier) the answer is
    an empty map, which is an ABSENCE: v9 had no way to say a family is
    unbacked on a device, so silence there means the question was never put,
    not that every platform backs everything.
    """
    from importlib.resources import as_file

    from .lane_eligibility import load_eligibility_table

    if contract_path_override is not None:
        table = load_eligibility_table(contract_path=contract_path_override)
    else:
        with as_file(packaged_contract_path()) as path:
            table = load_eligibility_table(contract_path=path)
    if not table.present:
        raise TesseraExportLaneError(
            "the packaged Tessera runtime contract publishes no "
            "lane_eligibility table, so no platform statement can be derived "
            "from it; an absent table is UNATTESTED, not a clean bill"
        )
    return {
        key: dict(entry.executes)
        for key, entry in sorted(table.platform_entries.items())
    }


def require_executes_derived_from_contract() -> tuple[str, ...]:
    """Principle 14: refuse when the lane spec and the runtime disagree.

    The lane spec's ``served_activation_quantization.executes`` is a claim
    about another runtime, so it is either equal to what that runtime's own
    published table implies, or it is refused.  There is no third answer and
    in particular no "the prose explains the difference": a ``rationale``
    field explains, it is never the value a gate reads.
    """
    from .lane_declarations import load_lane_spec

    derived = derive_executes()
    spec = load_lane_spec("tessera")
    declared = spec.served_activation_quantization
    if declared is None:
        raise TesseraExportLaneError(
            "lane_specs/tessera.json declares no "
            "served_activation_quantization, so the A-side of every Tessera "
            "rung would price to zero; that is a currency error, not a "
            "missing annotation"
        )
    if tuple(sorted(declared.executes)) != derived:
        raise TesseraExportLaneError(
            "PRINCIPLE 14: lane_specs/tessera.json declares executes="
            f"{sorted(declared.executes)} but the pinned runtime's packaged "
            f"contract publishes {list(derived)}.\n"
            "  The producer's claim about what the serving runtime executes "
            "must be DERIVED from the runtime's own machine-readable table. "
            "Re-read the table; never edit the list to silence this."
        )
    require_platform_executes_derived_from_contract(declared)
    return derived


def require_platform_executes_derived_from_contract(declared=None) -> dict:
    """The same refusal, per platform (PrismaQuant #529).

    ``executes`` is platform-blind, so it is silent about the question a
    producer targeting an AMD device has to answer first: does the pinned
    runtime run this family's route on THAT device at all? Contract v23
    publishes it, this derives it, and a lane spec that disagrees is refused
    for the same reason the family-level list is -- a claim about another
    runtime is derived or it is refused.

    A contract with no platform axis derives an empty map; the lane spec must
    then declare an empty map too, so "the runtime does not publish this yet"
    stays visible instead of reading as "every platform backs everything".
    """
    from .lane_declarations import load_lane_spec

    if declared is None:
        spec = load_lane_spec("tessera")
        declared = spec.served_activation_quantization
        if declared is None:
            raise TesseraExportLaneError(
                "lane_specs/tessera.json declares no "
                "served_activation_quantization")
    derived = derive_executes_by_platform()
    stated = {
        platform: dict(entry)
        for platform, entry in declared.executes_by_platform.items()
    }
    if stated != derived:
        raise TesseraExportLaneError(
            "PRINCIPLE 14: lane_specs/tessera.json declares "
            f"executes_by_platform={DIRECT_ASCII_SPACED_LAX.text(stated)} but the "
            "pinned runtime's packaged contract publishes "
            f"{DIRECT_ASCII_SPACED_LAX.text(derived)}.\n"
            "  What a platform executes is a claim about another runtime, so "
            "it is DERIVED from that runtime's own table or it is refused. "
            "Re-read the table; never edit the map to silence this."
        )
    return derived


# ---------------------------------------------------------------------------
# Gate 3 -- the structures the contract declares
# ---------------------------------------------------------------------------
def model_structure(model_path: str | Path) -> str:
    """``routed_moe`` if the checkpoint routes tokens to experts, else dense.

    Read from the checkpoint's own ``config.json``, because this is a fact
    about the artifact being built and not about the architecture family: the
    ``qwen3`` profile claims both ``Qwen3ForCausalLM`` and
    ``Qwen3MoeForCausalLM``, and only one of them is a structure the Tessera
    contract declares.
    """
    config_path = Path(model_path) / "config.json"
    if not config_path.exists():
        raise TesseraExportLaneError(
            f"{config_path} does not exist, so the checkpoint's structure "
            "cannot be read; the lane refuses rather than assuming dense"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    blocks = [config]
    for key in ("text_config", "thinker_config", "llm_config"):
        nested = config.get(key)
        if isinstance(nested, Mapping):
            blocks.append(nested)
    for block in blocks:
        for key in ROUTED_EXPERT_COUNT_KEYS:
            try:
                count = int(block.get(key) or 0)
            except (TypeError, ValueError):
                continue
            if count > 0:
                return STRUCTURE_ROUTED_MOE
    return STRUCTURE_DENSE


def require_declared_structure(model_path: str | Path) -> str:
    """Refuse a checkpoint no ADMISSIBLE cell of the packaged contract covers.

    Two refusals, and they are different facts an operator acts on differently:

    * the contract's ``structures`` vocabulary omits this class -- the runtime
      has said nothing about it, which is UNATTESTED;
    * the vocabulary names it, but every cell that covers it is refused by the
      contract's **own** ``evidence`` (``lane_eligibility.cell_evidence_admits``)
      -- the runtime measured those routes and published a defect.

    The second is why this gate reads admissible cells rather than the
    vocabulary.  Contract v17 DECLARED ``routed_moe`` while both its routed-MoE
    cells published ``evidence.smoke.status: "repetitive"`` -- a greedy smoke
    that degenerated -- so from v17 through v20 this gate refused every
    routed-MoE unit by the cells' own evidence; v20 added a BF16-source
    control sharing the symptom (``attribution: shared_with_reference``),
    which this producer read and still did not admit on (prismaquant #198).
    Reading the vocabulary alone would have let a MoE checkpoint past this
    gate on the strength of a structure name whose every cell the runtime
    itself reported as generating incorrectly.  Nothing here bans a structure
    (principle 1), and v21 (then pinned, Tessera #313) is that clause
    exercised: the runtime re-measured the smoke through the checkpoint's own
    chat template, both cells read ``recorded``, and the refusal lifted with
    no change to this gate -- re-pinning that contract was the review event.
    """
    from .lane_eligibility import cell_evidence_admits, load_eligibility_table

    table = load_eligibility_table(contract_path=packaged_contract_path())
    if not table.present:
        raise TesseraExportLaneError(
            "the packaged Tessera runtime contract carries no lane_eligibility "
            "table, so no structure is attested; absence is UNATTESTED"
        )
    structure = model_structure(model_path)
    if structure not in table.structures:
        raise TesseraExportLaneError(
            f"this checkpoint's structure is {structure!r} and the pinned "
            f"Tessera runtime declares structures {list(table.structures)}.\n"
            "  A checkpoint class absent from the published table is not "
            "attested. Do not replace its selected units with BF16 merely "
            "to build an artifact different from the allocation that priced it."
        )
    refusals = sorted({
        reason for cell in table.cells if cell.structure == structure
        for admits, reason in (cell_evidence_admits(cell),) if not admits
    })
    admissible = any(
        cell.structure == structure and cell_evidence_admits(cell)[0]
        for cell in table.cells
    )
    if not admissible:
        raise TesseraExportLaneError(
            f"this checkpoint's structure is {structure!r}: the pinned "
            "Tessera runtime declares it, but every cell covering it is "
            "refused by the contract's OWN published evidence.\n  "
            + "\n  ".join(refusals or ["the table carries no cell for it"])
            + "\n  This is a serving defect the runtime measured, not a ban "
            "this repository typed. Promoting the structure is a decision on "
            "the evidence -- it belongs to Rob (principle 9), not to a wider "
            "gate here."
        )
    return structure


# ---------------------------------------------------------------------------
# Gate 4 -- the external tools the arm shells out to
# ---------------------------------------------------------------------------
def require_producer_tools(
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Refuse unless every tool the lane DECLARES it shells out to is present.

    The arm calls two scripts in the Tessera repository, because a wire recipe
    with two homes is how the two halves of one format drift apart.  The cost
    of naming rather than vendoring is a dependency on a file in another
    repository -- and until 2026-09-03 that dependency was a hardcoded
    ``for`` loop in ``run-pipeline.sh`` plus a sentence in the lane spec's
    ``notes``.  Neither is something a gate can read, and neither would have
    survived a fourth lane: the loop names two paths for one lane.

    Now the roster lives in ``lane_specs/tessera.json``'s ``producer_tools``,
    where the reader who touches the lane sees it, and this gate iterates it.
    Since #1587 that roster holds only the supported package entry point
    ``src/tessera/export_serving.py`` (RobTand/tessera#687): the plan
    translation moved in-tree (``prismaquant.tessera_plan_writer``) and the
    campaign-side projection tool moved to the public installed-package
    ``campaign_tools`` roster. A tool declared
    ``unsupported_experiments`` is not refused, but it must name a tracking
    issue, which ``LaneProducerTool.from_dict`` enforces, and it is echoed
    on every run so the debt is visible where it is being incurred
    (RobTand/prismaquant#119).
    """
    import os

    from .lane_declarations import load_lane_spec

    env = os.environ if env is None else env
    spec = load_lane_spec("tessera")
    if not spec.producer_tools:
        raise TesseraExportLaneError(
            "lane_specs/tessera.json declares no `producer_tools`, but the "
            "arm shells out to Tessera's own plan translator and exporter. An "
            "undeclared external dependency is one nobody can check for, and "
            "one a tidy-up in the other repository deletes silently"
        )
    resolved: list[str] = []
    for tool in spec.producer_tools:
        root = str(env.get(tool.repo_env, "") or "").strip()
        if not root:
            raise TesseraExportLaneError(
                f"{tool.repo_env} is unset, so {tool.path} cannot be located. "
                "This repository NAMES Tessera's tools instead of vendoring "
                f"them; point {tool.repo_env} at the checkout of the pinned "
                "release."
            )
        path = Path(root.rstrip("/")) / tool.path
        if not path.is_file():
            raise TesseraExportLaneError(
                f"{path} does not exist. It is declared in "
                f"lane_specs/tessera.json's producer_tools as "
                f"stability={tool.stability!r}"
                + (f" ({tool.tracking_issue})" if tool.tracking_issue else "")
                + f": {tool.description}"
            )
        resolved.append(str(path))
    return tuple(resolved)




def unsupported_producer_tool_lines(spec) -> list[str]:
    """The arm's producer-tool debt, one line per unstable tool it calls.

    Since #1587 the export arm calls only the supported package entry
    point, so this is ``[]`` -- and the test that pins it
    (``test_lane_gate_recording``) fails the day a second, unstable tool is
    added to ``producer_tools`` without moving the campaign dependency back
    out.  The campaign roster's own debt is reported where it is incurred,
    not here: this is a statement about what the arm calls.
    """
    return [
        f"${{{tool.repo_env}}}/{tool.path} ({tool.tracking_issue})"
        for tool in spec.producer_tools if tool.stability != "supported"
    ]


# ---------------------------------------------------------------------------
# Gate 5 -- the producer checkout must package the pinned contract bytes
# ---------------------------------------------------------------------------
def require_producer_repo_is_pinned(
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Require the producer checkout to package the pinned contract bytes.

    Gate 1 checks the installed runtime. Gate 4 resolves producer tools
    through each declaration's repository environment variable. This gate
    hashes that checkout's ``runtime_contract.json`` against
    ``pin.contract_sha256``. It does not inspect Git HEAD, working-tree
    changes or encoder source bytes. A different checkout with the same
    packaged contract satisfies this predicate.

    The repo-relative location is DERIVED from the installed package's own
    path tail rather than typed, and both a ``src/`` layout and a flat one are
    accepted, because asserting another repository's directory layout is the
    kind of hand-assertion principle 14 refuses.  Absence is never read as
    agreement: a checkout that packages no contract is refused.
    """
    import os

    from .lane_declarations import load_lane_spec
    from .shipcard import file_sha256
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    env = os.environ if env is None else env
    pin = load_tessera_serving_runtime_pin()
    suffix = Path(*packaged_contract_path().parts[-3:])
    roots: list[str] = []
    for tool in load_lane_spec("tessera").producer_tools:
        root = str(env.get(tool.repo_env, "") or "").strip().rstrip("/")
        if not root or root in roots:
            continue
        roots.append(root)
        candidates = [Path(root) / "src" / suffix, Path(root) / suffix]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise TesseraExportLaneError(
                f"${tool.repo_env}={root} packages no {suffix} -- so the "
                "checkout that would ENCODE the wire cannot be shown to be "
                "the Tessera the serving pin attests. This repository names "
                "Tessera's tools instead of vendoring them; point "
                f"{tool.repo_env} at the pinned commit "
                f"({pin.producer_commit})."
            )
        digest = file_sha256(found)
        if digest != pin.contract_sha256:
            raise TesseraExportLaneError(
                f"${tool.repo_env}={root} is not the pinned Tessera: it "
                f"packages a contract hashing {digest}, and the pin names "
                f"{pin.contract_sha256}. The runtime that ATTESTS the route "
                "and the checkout that WRITES the bytes must be one object "
                "(principle 8); a producer-side import satisfying the pin "
                "while a second checkout encodes is exactly the split this "
                f"gate refuses. Check out {pin.producer_commit}, or move the pin in "
                "ONE reviewed commit."
            )
    return tuple(roots)


# ---------------------------------------------------------------------------
# Runtime-scoped export -- the allocation and source, not a model-wide guess
# ---------------------------------------------------------------------------
def require_serving_target(target=None, *, table=None):
    """Validate explicit v5 target input without inventing a per-unit claim."""
    from .lane_eligibility import (
        SCOPED_LANE_SCHEMAS, legacy_runtime_scope_refusal,
        load_eligibility_table,
    )
    from .tessera_serving_scope import ServingTarget

    if table is None:
        table = load_eligibility_table(contract_path=packaged_contract_path())
    if target is None:
        if table.schema in SCOPED_LANE_SCHEMAS:
            raise TesseraExportLaneError(
                "an explicit Tessera serving target is required for a scoped "
                "(v5 or later) export; "
                "supply platform, runtime image, execution mode and residency")
        return None
    if table.schema not in SCOPED_LANE_SCHEMAS:
        raise TesseraExportLaneError(legacy_runtime_scope_refusal(table.schema))
    try:
        validated = ServingTarget(**target.as_dict())
    except (AttributeError, TypeError, ValueError) as exc:
        raise TesseraExportLaneError(f"invalid Tessera serving target: {exc}") from exc
    if validated.platform not in table.platforms:
        raise TesseraExportLaneError(
            f"Tessera target platform {validated.platform!r} is not published "
            f"by this contract: {list(table.platforms)}")
    return validated


def _selected_glm_vision(profile, names) -> set[str]:
    if profile.declared_architectures() != ("Glm5NextForConditionalGeneration",):
        return set()
    prefixes = tuple(root + "." for root in profile.visual_root_prefixes())
    candidates = {name for name in names if name.startswith(prefixes)}
    if candidates:
        from tessera.export_serving import VISION_LINEAR

        return {name for name in candidates if VISION_LINEAR.fullmatch(name + ".weight")}
    return candidates


def _source_unit_shapes(model_path: str | Path, profile,
                        shards: dict[str, str] | None = None, *,
                        source_scope=None,
                        source_dtypes: dict | None = None,
                        selected_vision: frozenset[str] | set[str] = frozenset(),
                        ) -> dict[str, list[tuple[str, tuple]]]:
    """Read source headers and the shared name projection; never load weights.

    Keyed by the SOURCE unit: the checkpoint tensor name without its
    ``.weight`` leaf.  That is the lane's join key -- Tessera's
    ``plan_from_layer_config.py`` and its exporter match allocation names to
    checkpoint tensors directly, with no recipe rewrite -- so the shapes an
    allocation is checked against must be looked up in the same namespace.
    The recipe namespace (``NameProjection.recipe_unit``) differs from it on
    every profile whose ``live_to_recipe`` rewrites a prefix: glm5_next folds
    ``model.language_model.`` to ``model.``, and a GLM allocation keyed by
    source units then found no shape at all (PrismaQuant #1388).  The name
    projection still decides which tensors are body units (``MAPPED``). An
    explicitly declared out-of-body source scope may add its own checkpoint
    names. An explicit GLM vision selection uses the profile's multimodal map.

    ``shards``, when given, is filled with ``{tensor: shard basename}`` for
    every mapped tensor, so a carried producer roster can be checked against
    the shard each source tensor actually lives in. ``source_dtypes`` receives
    all exact header names and dtypes, including passthrough tensors.
    """
    from contextvars import copy_context

    from .footprint import _read_safetensors_header
    from .io_engine import ENGINE, ordered_io_windows
    from .name_projection import MAPPED, NameProjection, strip_weight_leaf
    from .source_prefetch import _unique_safetensor_shards

    paths = _unique_safetensor_shards(model_path)
    if not paths:
        raise TesseraExportLaneError(
            f"no indexed or model.safetensors source checkpoint under {model_path}")
    projection = NameProjection(profile)
    by_unit: dict[str, list[tuple[str, tuple]]] = {}
    seen: set[str] = set()
    # Each read takes the caller's context, which binds the checkpoint reader. This thread folds in shard order.
    for path, header in ordered_io_windows(paths, lambda pool, path: pool.submit(
            copy_context().run, _read_safetensors_header, str(path)).result, min(16, ENGINE.width)):
        for name, metadata in header.items():
            if name == "__metadata__":
                continue
            if name in seen:
                raise TesseraExportLaneError(
                    f"source checkpoint tensor {name!r} occurs in multiple shards")
            seen.add(name)
            if source_dtypes is not None:
                source_dtypes[name] = metadata.get('dtype') if isinstance(metadata, Mapping) else None
            unit = strip_weight_leaf(name)
            projected = projection.checkpoint_to_live(name, multimodal=unit in selected_vision)
            if (projected.outcome != MAPPED and
                    (source_scope is None or source_scope.live_name(name) is None)):
                continue
            shape = metadata.get("shape") if isinstance(metadata, Mapping) else None
            if not isinstance(shape, list) or any(
                    isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
                    for dim in shape):
                # Zero-size ancillary tensors need not make an otherwise valid
                # checkpoint unexportable; a selected one has no valid shape.
                shape = ()
            by_unit.setdefault(unit, []).append((name, tuple(shape)))
            if shards is not None:
                shards[name] = Path(path).name
    return by_unit


#: What produced the routed-expert bytes this export is about to ship, as the
#: one function that decides it answers (PrismaQuant #222).  Three values,
#: because a dense export is not a fallback:
#:
#: * ``priced_wires`` -- the allocation carried the producer's projection, its
#:   priced blobs were checked against their receipts here, and the exporter is
#:   handed those bytes (``--cached-expert-units``).  Priced == written.
#: * ``reencoded_from_source`` -- no projection was carried, so the routed
#:   units resolve on source-member shapes and the exporter RE-ENCODES them
#:   from the source checkpoint.  Legitimate, unchanged since before #183, and
#:   the bytes that ship are not the bytes the campaign priced.
#: * ``no_routed_units`` -- this allocation selects no routed expert unit at
#:   all, so no routed byte is produced by either path.
ROUTED_EXPERT_BYTES_PRICED_WIRES = "priced_wires"
ROUTED_EXPERT_BYTES_REENCODED = "reencoded_from_source"
ROUTED_EXPERT_BYTES_NONE = "no_routed_units"

#: The key :func:`require_assignment_scope`'s receipt carries it under ...
ROUTED_EXPERT_BYTES_KEY = "routed_expert_bytes"
#: ... and the key the build anchor carries the same value under, whence
#: ``lane_shipcard open --build-json`` stamps it onto the artifact's ship
#: record.  Namespaced there because that block is shared across lanes.
#:
#: **Absence is not a value.** A build anchor, shipcard or scope receipt
#: written before #222 carries neither key; a reader must take that as "this
#: preflight predates #222 and does not say", never as ``priced_wires``.
BUILD_ROUTED_EXPERT_BYTES_KEY = "tessera_routed_expert_bytes"


def _carried_expert_projection(meta: Mapping[str, Any], selected_routed: Mapping[str, str],
                               shards: Mapping[str, str], *,
                               carried_keys: Mapping[str, str] | None = None) -> tuple[str, dict | None]:
    """Re-bind the selected routed units to the projection the allocation carries.

    A carried projection is an UNLOCK, not a new requirement: an allocation
    that carries none keeps the pre-#183 lane exactly -- routed units resolve
    on their source-member shapes and a predicated cell is still refused for
    lacking the producer's executed-unit attestation -- so this returns no
    bundle.  What it will not do is read priced-wire receipts that are bound
    to nothing: an allocation carrying wires, stack formats or a wire
    directory with the projection stripped out is refused by name.

    When a projection IS carried, the producer's record is the only
    attestation of the executed unit: every selected routed unit must be a
    projected unit whose source tensor the producer hashed in the shard it
    actually lives in, each executed stack must be selected whole (every
    projected unit placed), and the selected rungs must agree with the
    allocation's stamps -- stack-uniform stacks against the allocator's
    ``tessera_expert_stack_formats`` stamp, and a mixed per-unit stack against
    the ``tessera_expert_unit_rungs`` stamp the v57 capability makes
    expressible (PrismaQuant #2319).  Every selected rung's priced blob must
    sit in the campaign's wire directory at its receipt's size.  The bytes are
    not read here: the bundle that comes back is what the exporter's
    ``--cached-expert-units`` intake consumes, and that intake hashes every
    blob against its receipt before framing it (``locate_expert_wire``'s
    contract, PrismaQuant #1378).

    Returned WITH the bundle, and not derived from it by the caller, is which
    of the two paths this run took (PrismaQuant #222).  The unlock is one
    decision and it is made here -- this is the only function that sees both
    the carried keys and whether any routed unit was selected -- so the receipt
    that names the path and the code that takes it cannot disagree.  Deriving
    it at the call site from ``bundle is not None`` would be a second rule for
    one question, and would read a dense export as a re-encode.
    """
    from .tessera_expert_projection import (
        EXPERT_WIRES_KEY, PROJECTION_KEY, STACK_FORMATS_KEY, UNIT_RUNGS_KEY,
        UNIT_RUNGS_SCHEMA, WIRE_DIR_KEY,
        ExpertProjectionError, carried_units, check_expert_wire_receipt,
        locate_expert_wire, require_unit_assignment,
    )
    from .tessera_formats import parse_tessera_format_name

    keys = {"projection": PROJECTION_KEY, "wires": EXPERT_WIRES_KEY,
            "stack_formats": STACK_FORMATS_KEY, "wire_dir": WIRE_DIR_KEY}
    if carried_keys is not None:
        keys.update(carried_keys)
    projection_key, wires_key = keys["projection"], keys["wires"]
    roots_key = keys.get("wire_roots")

    # No routed unit selected, no routed bytes: neither path runs, whatever the
    # allocation happens to carry.  Decided before the keys are read so a dense
    # export is never stamped as a fallback -- and it changes nothing below,
    # because every check that follows already iterates over ``selected_routed``.
    fallback = (ROUTED_EXPERT_BYTES_REENCODED if selected_routed
                else ROUTED_EXPERT_BYTES_NONE)
    carried = meta.get(projection_key)
    if carried is None:
        orphaned = sorted(key for key in (wires_key, keys["stack_formats"], keys["wire_dir"],
                                          roots_key)
                          if key is not None
                          if meta.get(key) is not None)
        if orphaned:
            raise TesseraExportLaneError(
                f"the allocation carries {orphaned} but no producer expert projection "
                f"({projection_key}); priced expert wires that are bound to no executed "
                "unit cannot be handed to the exporter (PrismaQuant #183)")
        return fallback, None
    try:
        source, units, stack_of = carried_units(carried)
        for name in sorted(selected_routed):
            unit = units.get(name)
            if unit is None:
                raise ExpertProjectionError(
                    f"{name}: selected routed expert unit is not in the carried producer "
                    "projection; the producer did not project it")
            tensor = unit["source_tensor"]
            hashed = source["tensors"].get(tensor)
            if hashed != shards.get(tensor):
                raise ExpertProjectionError(
                    f"{name}: the producer hashed {tensor} in shard {hashed!r}, the source "
                    f"checkpoint holds it in {shards.get(tensor)!r}")
        stack_formats, unit_rungs = require_unit_assignment(selected_routed, stack_of, units)
        stamped = meta.get(keys["stack_formats"])
        if stamped is not None and {k: v for k, v in stamped.items()
                if k in stack_formats} != stack_formats:
            raise ExpertProjectionError(
                f"the allocation's {keys['stack_formats']} stamp {stamped} disagrees with the "
                f"selected stack formats {stack_formats}")
        stamped_units = meta.get(UNIT_RUNGS_KEY)
        expected_units = {"schema": UNIT_RUNGS_SCHEMA, "stacks": unit_rungs}
        if unit_rungs and stamped_units != expected_units:
            raise ExpertProjectionError(
                f"the allocation carries mixed per-unit rungs but its "
                f"{UNIT_RUNGS_KEY} stamp "
                f"{stamped_units if stamped_units is not None else '<absent>'} "
                "does not name them for the selected units")
        if not unit_rungs and stamped_units is not None and stamped_units != expected_units:
            raise ExpertProjectionError(
                f"the allocation's {UNIT_RUNGS_KEY} stamp {stamped_units} "
                "names mixed per-unit rungs the selection does not carry")
        wire_dir = meta.get(keys["wire_dir"])
        roots = meta.get(roots_key) if roots_key is not None else None
        if roots_key is not None and (not isinstance(roots, Mapping) or
                                      set(roots) != set(selected_routed)):
            raise ExpertProjectionError("selected expert wire roots do not cover exact routed units")
        if roots_key is None and (not isinstance(wire_dir, str) or not wire_dir):
            raise ExpertProjectionError(
                f"the allocation names no {keys['wire_dir']} for its priced expert wires")
        wires = meta.get(wires_key)
        if not isinstance(wires, Mapping):
            raise ExpertProjectionError(
                f"the allocation carries a producer projection but no {wires_key}")
        records = {}
        for name, fmt in sorted(selected_routed.items()):
            family, q256 = parse_tessera_format_name(fmt)
            record = wires.get(name)
            if record is None:
                raise ExpertProjectionError(
                    f"{name}: selected {fmt} has no priced wire receipt in the allocation")
            # Name, rung, directory and size only: the exporter's
            # ``--cached-expert-units`` intake reads and hashes every blob
            # against ``blob_sha256`` (``verify_cached_unit``) before it frames
            # it, so reading the bytes here too hashed each wire twice -- 153 GB
            # of serial NFS reads before a GLM-5.3 export (PrismaQuant #1378).
            record = check_expert_wire_receipt(
                record, name=name, unit=units[name], q256=int(q256),
                grid=family.payload_grid().name)
            root = roots[name] if roots is not None else wire_dir
            if not isinstance(root, str) or not root:
                raise ExpertProjectionError(f"{name}: selected priced wire has no root")
            locate_expert_wire(record, name=name, wire_dir=Path(root))
            records[name] = record
    except ExpertProjectionError as exc:
        raise TesseraExportLaneError(f"expert projection: {exc}") from exc
    # A carried projection that no selected unit rides is still not priced
    # wires shipping: ``records`` is empty and the exporter re-encodes nothing,
    # so ``fallback`` (``no_routed_units``) is the honest answer.
    return (ROUTED_EXPERT_BYTES_PRICED_WIRES if selected_routed else fallback), {
        "source": source, "units": records, "stacks": stack_formats,
        **({"unit_rungs": unit_rungs} if unit_rungs else {}),
        "wire_dir": wire_dir,
        **({"wire_roots_by_unit": dict(roots)} if roots is not None else {}),
        "geometry": {name: (units[name]["rows"], units[name]["cols"])
                     for name in selected_routed}}


#: Content-addressed bundles share the existing campaign wire directory; the
#: driver reads the selected path from the build anchor rather than guessing.
CACHED_EXPERT_UNITS_PREFIX = "cached_expert_units"


def selected_cached_units_manifest(assignment: Mapping[str, str], metadata: Mapping[str, Any],
                                   handoff: Mapping[str, Any], data: Any, *, schema: str,
                                   research_proposal: Mapping[str, Any] | None = None,
                                   catalog_extension: Mapping[str, str] | None = None,
                                   producer_packages: Mapping[str, Any] | None = None) -> dict:
    """Close the exact measured dense and expert wires selected by an allocation.

    This is metadata publication, never an encoder. The joint preparation has
    already checked original source/H against each measured wire. The producer's
    ``CachedUnitBundle`` and ``verify_cached_unit`` recheck current checkpoint,
    H, settings, encoder and wire bytes at export intake. A selected interpolated
    rate has no original wire and is refused here, not silently re-encoded.

    Every receipt, identity and geometry check stays here, and each selected
    blob is located inside the wire directory and sized against its receipt.
    The bytes themselves are not read here: the exporter hashes every blob as
    it reads it (``verify_cached_unit``), with the identity recomputed from
    source and Hessian, so a build-time pass would read the whole selected wire
    set only to refuse earlier (PrismaQuant #641, #643).
    """
    from .tessera_expert_projection import (
        EXPERT_WIRES_KEY, POPULATION_KEY, PROJECTION_KEY, WIRE_DIR_KEY,
        ExpertProjectionError, cached_units_manifest, carried_units,
        expand_stack_decision_assignment, check_expert_wire_receipt,
        locate_expert_wire,
    )
    from .tessera_formats import parse_tessera_format_name
    from .activation_operators import candidate_activation, weight_format
    from tessera.cached_unit import ENCODING_INPUT_SCHEMA, INPUT_SCHEMA

    provenance = handoff.get("provenance", {})
    state = provenance.get("tessera_joint_allocation", {}).get("status")
    if research_proposal is None:
        if state != "research_metadata_handoff":
            raise TesseraExportLaneError("selected cache requires the completed joint allocation handoff")
    else:
        from .tessera_research_proposal import require_research_proposal_assignment
        from .layer_config import canonicalize_assignment
        require_research_proposal_assignment(research_proposal, assignment, canonicalize_assignment)
        if (state != 'research_sampled_joint_panel' or
                research_proposal.get('pilot') != provenance.get('joint_eval') or
                research_proposal.get('original_joint_plan_sha256') !=
                    provenance.get('tessera_joint_allocation', {}).get('plan_sha256') or
                research_proposal.get('original_prepared') !=
                    provenance.get('tessera_joint_allocation', {}).get('prepared')):
            raise TesseraExportLaneError('selected cache research pilot binding differs')
    if data.unit_scope is not None or set(data.census["unit_shapes"]) != set(handoff.get("costs", {})):
        raise TesseraExportLaneError("selected cache requires the complete joint campaign roster")
    carried = provenance.get(PROJECTION_KEY)
    if carried is None or metadata.get(PROJECTION_KEY) != carried:
        raise TesseraExportLaneError("selected cache needs the exact carried producer projection")
    if data.payload.get("provenance", {}).get(PROJECTION_KEY) != carried:
        raise TesseraExportLaneError("selected cache producer projection differs from the measured campaign")
    try:
        source, units, stack_of = carried_units(carried)
        selected, _owners = expand_stack_decision_assignment(
            assignment, metadata.get(POPULATION_KEY), units=units, stack_of=stack_of,
            costs=handoff.get("costs"))
    except ExpertProjectionError as exc:
        raise TesseraExportLaneError(f"selected cache projection: {exc}") from exc
    from .tessera_census_cache import census_roster_selection
    selected = census_roster_selection(selected, data.census["unit_shapes"], TesseraExportLaneError)
    wire_dir = Path(provenance["wire_dir"]).resolve()
    # The allocator's recorded root must still name the handoff root: both
    # sides describe WHICH root the selection was priced against.  The
    # loader payload's provenance wire_dir names the root the receipts were
    # measured under and may legitimately differ as a string; the per-unit
    # content identity against those receipts is carried by the priced
    # records and enforced at intake, so it is recorded by callers rather
    # than gated here by path equality.
    if metadata.get(WIRE_DIR_KEY) != str(wire_dir):
        raise TesseraExportLaneError("selected cache wire directory differs from the joint handoff")
    selected_expert_receipts = metadata.get(EXPERT_WIRES_KEY, {})
    if not isinstance(selected_expert_receipts, Mapping):
        raise TesseraExportLaneError("selected cache expert receipts are missing")
    from contextlib import nullcontext
    from .joint_catalog_extension import (EncoderAdoptionValidation, streamed_fences,
        require_selected_catalog_cell, require_extension, extension_run_header, _json)
    rooted = schema == "tessera.cached_units.v2"
    if rooted:
        if (research_proposal is not None or not catalog_extension
                or provenance.get("catalog_extension") != catalog_extension):
            raise TesseraExportLaneError("rooted selected cache requires the accepted catalog extension")
        extension = _json(catalog_extension, "selected catalog extension")
        allocation = provenance["tessera_joint_allocation"]
        require_extension(catalog_extension,
            run_header=extension_run_header(catalog_extension),
            plan_sha256=allocation["plan_sha256"],
            prepared_sha256=allocation["prepared"]["sha256"])
        extended_plan = _json(extension["inputs"]["extended_plan"], "selected extended plan")
        if extended_plan["inputs"].get("candidate_overlay") != data.inputs.get("candidate_overlay"):
            raise TesseraExportLaneError("selected overlay differs from the accepted extended plan")
        if not isinstance(producer_packages, Mapping):
            raise TesseraExportLaneError("rooted selected cache requires exact producer packages")
    elif catalog_extension is not None or producer_packages is not None:
        raise TesseraExportLaneError("catalog adoption requires the rooted selected cache schema")
    policy_bound = extended_plan.get("served_activation_policy") if rooted else None
    policy = None
    if policy_bound is not None:
        from .joint_served_activation import verify_policy, require_priced_activation
        policy = verify_policy(policy_bound, original_prepared=extension["inputs"]["original_prepared"])
    records, wire_roots, unit_roots, adoptions, proofs = {}, {}, {}, {}, {}
    served_activations = {}
    # A selected overlay wire whose stat fence drifted is re-hashed on the
    # assigned-CPU pool while the walk continues; every re-hash is proven
    # when this block exits, before the manifest is built (PQ #1522).
    with (EncoderAdoptionValidation() if rooted else nullcontext()) as validation, \
            (streamed_fences() if rooted else nullcontext()) as fences:
        for name, fmt in sorted(selected.items()):
            if fmt == "BF16":
                continue
            parsed = parse_tessera_format_name(fmt)
            if parsed is None:
                raise TesseraExportLaneError(f"{name}: selected {fmt} is not a Tessera cached wire")
            family, q256 = parsed
            row = handoff["costs"][name].get(fmt)
            base = weight_format(fmt)
            measured_row = data.payload["costs"][name].get(base)
            cell = data.cells.get((name, base))
            if (not isinstance(row, Mapping) or not isinstance(measured_row, Mapping)
                    or cell is None or measured_row.get("output_mse_measured") is not True):
                raise TesseraExportLaneError(
                    f"{name}@{fmt}: selected rung has no exact measured joint wire; "
                    "acquire and qualify that wire before export")
            record = cell["record"]
            sealed_unit = data.manifest["identity"]["units"][name]
            if record["identity"].get("source") != sealed_unit["weight"]:
                raise TesseraExportLaneError(f"{name}@{fmt}: selected wire source differs from checkpoint seal")
            # The root this cell's bytes are read from: the handoff root, or,
            # for a catalog-adopted cell, its catalog row's own directory
            # (chosen below). ``locate_expert_wire`` gates that final root once
            # (present, regular, non-symlink, directly in the root, receipted
            # size) against ``record``, which ``require_selected_catalog_cell``
            # holds equal to the catalog row's record. Content identity is
            # enforced at intake by ``verify_cached_unit`` (#1513, #641/#643).
            cell_wire_dir = wire_dir
            if record["identity"].get("encoder_source_sha256") != data.manifest["identity"]["encoder_source_sha256"]:
                if not rooted:
                    raise TesseraExportLaneError(f"{name}@{fmt}: selected wire encoder differs from checkpoint seal")
                accepted = require_selected_catalog_cell(data, name, base, validation=validation,
                                                         fences=fences)
                adoptions[name] = accepted["adoption"]
                if candidate_activation(fmt) is None:
                    if policy is None:
                        raise TesseraExportLaneError(f"{name}: added A4 selection needs the accepted served activation policy")
                    scale = require_priced_activation(policy_bound, policy, name, fmt,
                        accepted["qualification_activation"], row.get("joint_operator_identity", {}))
                    if scale is None or row.get("input_global_scale") != scale:
                        raise TesseraExportLaneError(f"{name}: selected price differs from served policy scale")
                    served_activations[name] = {
                        "group": row["joint_operator_identity"]["served_activation_policy"]["group"],
                        "input_global_scale": scale}
                cell_wire_dir = Path(accepted["wire_root"])
                # A cell no reseal proof covers was admitted unproven, in dev
                # mode only (``validated_encoder_adoption``, PQ #1147): it has
                # no proof and no proof-bound producer package to compare. The
                # exporter still needs this seal's producer package below.
                proof = accepted["proof"]
                if proof is not None:
                    seal = record["identity"]["encoder_source_sha256"]
                    if producer_packages.get(seal) != accepted["producer_package"]:
                        raise TesseraExportLaneError(f"{name}: producer package differs from accepted migration proof")
                    proofs[proof["sha256"]] = proof
            expected_hessian = (sealed_unit.get("hessian") if
                                measured_row.get("hessian_identity", {}).get("applied") is True else None)
            if (record["identity"].get("calibration") or {}).get("hessian") != expected_hessian:
                raise TesseraExportLaneError(f"{name}@{fmt}: selected wire Hessian differs from checkpoint seal")
            expected_schema = INPUT_SCHEMA if name in units else ENCODING_INPUT_SCHEMA
            if record["identity"].get("schema") != expected_schema:
                raise TesseraExportLaneError(f"{name}@{fmt}: cached identity schema differs from unit kind")
            if row.get("joint_operator_identity", {}).get("source_weight", {}).get("shape") != list(
                    data.census["unit_shapes"][name]):
                raise TesseraExportLaneError(f"{name}@{fmt}: joint source geometry differs from campaign")
            if name in units:
                if selected_expert_receipts.get(name) != record:
                    raise TesseraExportLaneError(f"{name}@{fmt}: selected expert receipt differs from measured wire")
                try:
                    record = check_expert_wire_receipt(
                        record, name=name, unit=units[name], q256=int(q256),
                        grid=family.payload_grid().name)
                    locate_expert_wire(record, name=name, wire_dir=cell_wire_dir)
                except ExpertProjectionError as exc:
                    raise TesseraExportLaneError(f"{name}@{fmt}: {exc}") from exc
            else:
                recipe = record["identity"].get("recipe", {})
                if (record["identity"].get("unit") != name or
                        recipe.get("grid") != family.payload_grid().name or
                        recipe.get("q256") != int(q256)):
                    raise TesseraExportLaneError(f"{name}@{fmt}: dense wire identity differs from selected rung")
                try:
                    locate_expert_wire(record, name=name, wire_dir=cell_wire_dir)
                except ExpertProjectionError as exc:
                    raise TesseraExportLaneError(f"{name}@{fmt}: {exc}") from exc
            records[name] = record
            if rooted:
                root_id = text_sha256hex(str(cell_wire_dir))
                wire_roots[root_id] = str(cell_wire_dir)
                unit_roots[name] = root_id
    if not records:
        raise TesseraExportLaneError("selected cache has no selected Tessera wires")
    if rooted:
        seals = {record["identity"]["encoder_source_sha256"] for record in records.values()}
        if not seals <= set(producer_packages):
            raise TesseraExportLaneError("selected cache is missing an exact historical producer package")
        return {"schema": schema, "source": source, "units": records,
                "wire_roots": wire_roots, "unit_roots": unit_roots,
                "producer_packages": {seal: producer_packages[seal] for seal in sorted(seals)},
                "encoder_adoptions": adoptions,
                "served_activation_policy": policy_bound,
                "served_activations": served_activations,
                "reuse_authority": {"catalog_extension": dict(catalog_extension),
                    "candidate_overlay": dict(data.inputs["candidate_overlay"]),
                    "checkpoint_encoder_source_sha256": data.manifest["identity"]["encoder_source_sha256"],
                    "encoder_source_proofs": [proofs[key] for key in sorted(proofs)]}}
    try:
        return cached_units_manifest(source, records, schema=schema)
    except ExpertProjectionError as exc:
        raise TesseraExportLaneError(f"selected cache: {exc}") from exc


def write_cached_expert_units(projection: Mapping[str, Any]) -> Path:
    """Write the producer's cached-unit bundle beside the priced wires.

    The exporter reads the bundle's files from the manifest's own directory,
    so the manifest lives in the campaign's wire directory and nowhere else;
    the schema is the producer's constant, imported rather than restated, and
    a checkout whose producer has no such API cannot bundle (refused by name).
    """
    from .cluster_campaign import CampaignContractError, _atomic_write_new_bytes
    from .tessera_expert_projection import ExpertProjectionError, cached_units_manifest

    try:
        from tessera.cached_unit import CACHE_SCHEMA
    except ImportError as exc:
        raise TesseraExportLaneError(
            "cannot bundle the priced expert wires: this checkout's tessera has no "
            "cached_unit bundle API (tessera.cached_unit.CACHE_SCHEMA); the exporter's "
            "--cached-expert-units intake needs the release producer (PrismaQuant #192)"
        ) from exc
    try:
        manifest = cached_units_manifest(projection["source"], projection["units"],
                                         schema=CACHE_SCHEMA)
    except ExpertProjectionError as exc:
        raise TesseraExportLaneError(f"expert projection: {exc}") from exc
    encoded = indent2_json_file_bytes(manifest)
    digest = bytes_sha256hex(encoded)
    destination = Path(projection["wire_dir"]) / f"{CACHED_EXPERT_UNITS_PREFIX}.{digest}.json"
    try:
        _atomic_write_new_bytes(destination, encoded)
    except CampaignContractError as exc:
        # Another allocation can publish this same immutable content. Reuse
        # only its exact bytes; a conflicting entry is never overwritten.
        try:
            if destination.is_symlink() or not destination.is_file() or destination.read_bytes() != encoded:
                raise TesseraExportLaneError(
                    f"cached-unit manifest conflicts with its content address: {destination}") from exc
        except OSError as read_error:
            raise TesseraExportLaneError(
                f"cannot verify existing cached-unit manifest: {destination}") from read_error
    return destination


def require_fused_rung_coherence(assignment: Mapping[str, str], profile,
                                 contract_path: str | Path) -> dict | None:
    """Refuse a fused module whose Tessera members no serve has covered.

    The pinned contract's ``fused_module`` block licenses a rate per member,
    and its ``mixed_rung_receipt`` says whether a vLLM serve has covered a
    module whose members took different rungs (false while only a decode
    identity backs the licence).  The allocator reads the licence
    (``promote_fused``); this is where the receipt is read, so a stamp that
    nothing consumed becomes a refusal (RobTand/prismaquant#1320).

    Groups come from the allocator's own ``_fused_sibling_groups``, and the
    licence from the same packaged contract bytes the route gate resolves
    against, so the fold and this gate cannot disagree about one runtime.  A
    group whose members share one format never asks the question, so the
    block is read only when a mixed group exists.  Returns ``None`` for no
    mixed group, else the groups and the licence answer for the shipcard.
    """
    from .allocator_candidates import _fused_sibling_groups
    from .activation_operators import candidate_activation, weight_format
    from .tessera_formats import format_promotion_class
    from .tessera_runtime_contract import TesseraContractError, _parse_fused_module

    grouped, _ = _fused_sibling_groups(list(assignment), profile)
    mixed = {key: {name: assignment[name] for name in sorted(members)}
             for key, members in sorted(grouped.items())
             if len({assignment[name] for name in members}) > 1
             and any(assignment[name].startswith("TESSERA_") for name in members)}
    if not mixed:
        return None

    def _detail(groups):
        return "; ".join(
            f"{key}: " + ", ".join(f"{name}={fmt}" for name, fmt in members.items())
            for key, members in groups.items())

    activation_mixed = {key: members for key, members in mixed.items()
                        if len({candidate_activation(fmt) for fmt in members.values()}) > 1}
    if activation_mixed:
        raise TesseraExportLaneError(
            f"fused siblings must share one activation_contract: {_detail(activation_mixed)}")
    unlicensed = {key: members for key, members in mixed.items()
                  if len({format_promotion_class(weight_format(fmt)) for fmt in members.values()}) != 1}
    if unlicensed:
        raise TesseraExportLaneError(
            f"{len(unlicensed)} fused module(s) mix decoder families, which no "
            f"licence permits (one fused tensor has one decoder): {_detail(unlicensed)}")
    try:
        licence = _parse_fused_module(
            json.loads(Path(contract_path).read_text(encoding="utf-8")), str(contract_path))
        per_member = licence.is_per_member("q256")
    except (OSError, ValueError, TesseraContractError) as exc:
        raise TesseraExportLaneError(
            f"{len(mixed)} fused module(s) carry per-member rungs and the packaged "
            f"contract does not license them: {exc}: {_detail(mixed)}") from exc
    if not per_member:
        raise TesseraExportLaneError(
            f"{len(mixed)} fused module(s) carry per-member rungs but the packaged "
            f"contract marks q256 shared: {_detail(mixed)}")
    if not licence.mixed_rung_receipt:
        raise TesseraExportLaneError(
            f"{len(mixed)} fused module(s) carry per-member rungs and the packaged "
            "contract publishes mixed_rung_receipt=false: the licence is proven by "
            "a decode identity, and no serve has covered such a module. "
            f"{_detail(mixed)}")
    return {"mixed_rung_groups": sorted(mixed), "licence": licence.answer()}


def _check_head_passthrough(model_path, profile, source_dtypes) -> None:
    from .output_head import checkpoint_config, config_declares_tied_embeddings

    tensor = profile.lm_head_name() + ".weight"
    if tensor not in source_dtypes and config_declares_tied_embeddings(checkpoint_config(model_path)):
        tensor = profile.embedding_name() + ".weight"
    if source_dtypes.get(tensor) != "BF16":
        raise TesseraExportLaneError(f"{tensor}: output head passthrough requires a BF16 source tensor")


def require_assignment_scope(model_path: str | Path, assignment_path: str | Path,
                             *, target=None, admit_research_routes: bool = False) -> dict | None:
    """Re-resolve selected Tessera units before the external translator runs.

    ``admit_research_routes`` is the explicit per-run override (#1275): a unit
    whose route is not backed, or whose regimes are not all device_qualified,
    is RECORDED in ``report["research_route_admitted"]`` (route status and the
    qualifications the gate saw) instead of refused.  Every other refusal --
    shape, context, predicate, an unresolvable route -- stays strict, and the
    default keeps the gate exactly as it was.

    The existing translator still owns serialization and expert aggregation.
    Packed allocation decisions resolve through their population member map
    to exact two-dimensional producer source units for these checks. The
    serialized allocation remains packed. For a dense unit these are source-member
    shapes, not a claim about a fused execution unit, so a predicated cell is
    refused.  A routed expert unit resolves the same way UNLESS the allocation
    carries the producer's own projection (PrismaQuant #183), which unlocks
    the stronger reading: the producer's record attests the executed unit's
    geometry, so a predicated cell resolves on it, and the priced bytes are
    checked against their receipts here, where they are about to be handed to
    the exporter.  See :func:`_carried_expert_projection` for what that
    binding refuses by name.

    Either way the receipt SAYS which it was, under
    :data:`ROUTED_EXPERT_BYTES_KEY` (#222): the fallback is a legitimate lane
    and is not refused here, but an export whose routed bytes were re-encoded
    from source rather than taken from the campaign's priced wires is not the
    same artifact, and a consumer must not have to infer which one it holds
    from the absence of another key.
    """
    from .lane_eligibility import (
        QUALIFICATION_DEVICE_QUALIFIED, ROUTE_STATUS_BACKED,
        ROUTE_STATUS_BACKED_WITH_SERVE_FLAG, cell_matches_serving_context,
        load_eligibility_table, load_published_formats, resolve_unit_route,
        unit_structural_facts,
    )
    from .tessera_runtime_contract import pinned_tensor_parallel_limits, tp_world_admission
    from .layer_config import canonicalize_assignment, layer_config_entries, layer_config_metadata
    from .model_profiles import detect_profile
    from .tessera_expert_projection import (
        POPULATION_KEY, PROJECTION_KEY, ExpertProjectionError, carried_units,
        expand_stack_decision_assignment,
    )
    from .tessera_serving_scope import (
        recipe_serving_metadata, require_unit_serving_context, serving_scope_tp_degree, unit_structure_from_profile,
    )
    from .activation_operators import candidate_activation

    path = packaged_contract_path()
    table = load_eligibility_table(contract_path=path)
    # An old context-free export remains the old export. Explicitly scoped
    # queries never borrow a legacy table's global runtime identity.
    try:
        payload = json.loads(Path(assignment_path).read_bytes())
        meta = layer_config_metadata(payload) | recipe_serving_metadata(payload, where=str(assignment_path))
        if target is None:
            return require_serving_target(target, table=table)
        assignment = canonicalize_assignment(layer_config_entries(payload, where=str(assignment_path)))
        scope = meta.get("tessera_serving_scope")
        if not isinstance(scope, Mapping):
            raise TesseraExportLaneError(
                "allocation carries no tessera_serving_scope; re-allocate with an explicit target")
        if scope["target"] != target.as_dict():
            raise TesseraExportLaneError(
                "export target disagrees with the allocation target: "
                f"export={target.as_dict()}, allocation={scope['target']}")
        target = require_serving_target(target, table=table)
        tp_degree = serving_scope_tp_degree(scope)
        by_unit = scope["by_unit"]
        population = meta.get(POPULATION_KEY)
        member_owners = {}
        if isinstance(population, Mapping) and "stack_decisions" in population:
            # Resolve only the population's explicit map. The config retains
            # packed decisions; geometry and wire checks operate on the exact
            # source units the producer projected for those decisions.
            try:
                _source, source_units, stack_of = carried_units(meta.get(PROJECTION_KEY))
                assignment, member_owners = expand_stack_decision_assignment(
                    assignment, population, units=source_units, stack_of=stack_of)
            except ExpertProjectionError as exc:
                raise TesseraExportLaneError(f"expert projection: {exc}") from exc
        selected = {name: fmt for name, fmt in assignment.items()
                    if fmt.startswith("TESSERA_")}
        profile = detect_profile(str(model_path))
        from .output_head import is_lm_head_name
        from .tessera_menu import tessera_output_head_formats

        head = {name: fmt for name, fmt in assignment.items() if is_lm_head_name(name, profile)}
        head_passthrough = bool(head) and all(fmt in ("BF16", "PASSTHROUGH") for fmt in head.values())
        if len(head) > 1 or (head and not head_passthrough and next(iter(head.values())) not in
                             tessera_output_head_formats(model_path, profile, target.context("dense"),
                                                         tensor_parallel=tp_degree)):
            raise TesseraExportLaneError(f"output head refused by pinned producer or serving contract: {head}")
        fused_module = require_fused_rung_coherence(assignment, profile, path)
        shards: dict[str, str] = {}
        mtp_meta = meta.get('mtp_selection', {})
        mtp_wires = mtp_meta.get('mtp_expert_wires', {}) if isinstance(mtp_meta, Mapping) else {}
        mtp_names = set(mtp_wires) if isinstance(mtp_wires, Mapping) else set()
        mtp_scope = profile.source_scope('mtp', model_path) if mtp_names else None
        if mtp_names:
            from .name_projection import MAPPED, NameProjection
            body_projection = NameProjection(profile)
            if not mtp_names <= set(selected):
                raise TesseraExportLaneError('MTP wire roster includes an unselected unit')
            for name in mtp_names:
                tensor = name + '.weight'
                if (mtp_scope.live_name(tensor) is None or
                        body_projection.checkpoint_to_live(tensor).outcome == MAPPED):
                    raise TesseraExportLaneError(
                        f'{name}: MTP priced wire is outside the disjoint profile MTP source scope')
        source_dtypes = {} if head_passthrough else None
        shapes = _source_unit_shapes(model_path, profile, shards, source_scope=mtp_scope, source_dtypes=source_dtypes,
                                     selected_vision=_selected_glm_vision(profile, selected))
        if head_passthrough:
            _check_head_passthrough(model_path, profile, source_dtypes)
        structures = {name: unit_structure_from_profile(name, profile) for name in selected}
        # The producer's projection first: it is the structural refusal, it is
        # cheaper than a route resolution, and it is what attests the executed
        # geometry the rest of this loop resolves a routed unit on.
        routed_expert_bytes, projection = _carried_expert_projection(
            meta, {name: fmt for name, fmt in selected.items()
                   if structures[name] == STRUCTURE_ROUTED_MOE and name not in mtp_names},
            shards)
        mtp_routed_bytes, mtp_projection = _carried_expert_projection(
            mtp_meta, {name: selected[name] for name in mtp_names
                       if name in selected and structures[name] == STRUCTURE_ROUTED_MOE},
            shards, carried_keys={
                'projection': 'mtp_expert_projection',
                'wires': 'mtp_expert_wires',
                'stack_formats': 'mtp_expert_stack_formats',
                'wire_dir': 'mtp_expert_wire_dir',
                'wire_roots': 'mtp_expert_wire_roots'}) if mtp_names else (ROUTED_EXPERT_BYTES_NONE, None)
        attested = {**(projection["geometry"] if projection is not None else {}),
                    **(mtp_projection["geometry"] if mtp_projection is not None else {})}
        formats = load_published_formats(contract_path=path)
        limits = pinned_tensor_parallel_limits(table_sha256=table.contract_sha256) if tp_degree > 1 and selected else None
        routes = {}
        admitted_research: dict[str, dict] = {}
        for name, fmt in sorted(selected.items()):
            geometry = attested.get(name)
            if geometry is None:
                matches = shapes.get(profile.lm_head_name() if name in head else name, ())
                if len(matches) != 1 or len(matches[0][1]) != 2:
                    raise TesseraExportLaneError(
                        f"{name}: scoped export needs one exact 2-D source checkpoint shape; "
                        f"found {list(matches)}. Packed or aggregate source units require "
                        "the producer's explicit projection, not a guessed slice.")
                geometry = matches[0][1]
            structure = structures[name]
            operator = candidate_activation(fmt)
            expected = replace(target.context(structure), activation_contract=operator)
            owner = member_owners.get(name, name)
            context_payload = by_unit.get(owner)
            if name not in by_unit and name in mtp_names:
                # The historical body scope has no MTP row. The disjoint
                # profile scope and producer projection establish its source
                # and geometry; the current target and cell gate below decide
                # its serving context, without claiming a historical stamp.
                context_payload = expected.as_dict()
            if name != owner and name in by_unit and by_unit[name] != context_payload:
                raise TesseraExportLaneError(
                    f"{name}: source serving context disagrees with packed decision {owner}")
            try:
                require_unit_serving_context(context_payload, expected, unit=name, fmt=fmt)
            except (TypeError, ValueError) as exc:
                raise TesseraExportLaneError(str(exc)) from exc
            rows, columns = geometry
            facts = unit_structural_facts(
                name, fmt, is_routed_moe=structure == STRUCTURE_ROUTED_MOE,
                # Tessera's per-Linear wire has no split codebooks. Expert
                # aggregation remains the producer's job, not a local guess.
                role_split=False, in_features=columns, out_features=rows,
                published_formats=formats)
            if name not in attested:
                predicated = [cell.id for cell in table.cells
                              if cell.family == facts.payload_family and cell.covers_rung(facts)
                              and cell_matches_serving_context(cell, expected) and cell.predicates]
                if predicated:
                    raise TesseraExportLaneError(
                        f"{name}: selected route is unattested at this boundary: cells "
                        f"{predicated} carry predicates requiring the producer's "
                        "executed-unit projection; source-member dimensions do not attest "
                        "a fused execution shape")
            route = resolve_unit_route(facts, table, **target.as_dict(), activation_contract=operator)
            legal, reason = tp_world_admission(facts.payload_family, tp_degree, limits, regimes=route.regimes)
            if not legal:
                raise TesseraExportLaneError(f"{name}: {reason}")
            if (route.route_status not in (ROUTE_STATUS_BACKED, ROUTE_STATUS_BACKED_WITH_SERVE_FLAG)
                    or any(row.qualification != QUALIFICATION_DEVICE_QUALIFIED for row in route.regimes)):
                if not admit_research_routes:
                    raise TesseraExportLaneError(
                        f"{name}: selected Tessera route is {route.route_status}: "
                        f"{route.unattested_reason or 'every regime must be device_qualified and native'}")
                admitted_research[name] = {
                    "route_status": route.route_status,
                    "qualifications": sorted({row.qualification for row in route.regimes}),
                }
            routes[name] = route.as_dict()
        report = {"target": target.as_dict(), "by_unit": routes,
                  **({"tp_degree": tp_degree} if "tp_degree" in scope else {}),
                  "contract": table.provenance(),
                  # Which path produced the routed bytes, as the function that
                  # chose it answered -- never re-derived from what else is in
                  # this report (#222).
                  ROUTED_EXPERT_BYTES_KEY: routed_expert_bytes}
        if admit_research_routes:
            report["research_route_admitted"] = admitted_research
        if projection is not None:
            report["expert_projection"] = projection
        if mtp_projection is not None:
            report['mtp_expert_projection'] = mtp_projection
            report['mtp_routed_expert_bytes'] = mtp_routed_bytes
        if fused_module is not None:
            report["fused_module"] = fused_module
        return report
    except TesseraExportLaneError:
        raise
    except (OSError, ValueError, TypeError, KeyError, struct.error) as exc:
        raise TesseraExportLaneError(f"cannot attest selected Tessera export scope: {exc}") from exc


# ---------------------------------------------------------------------------
# Gate 7 -- the inputs the allocation was PRICED under
# ---------------------------------------------------------------------------
#: The identity fields an H-aware allocation must be bound against.  Spelled
#: here rather than imported from ``tessera_hessian`` so the gate can refuse
#: on a machine that can read the metadata without loading the ``tessera``
#: package; ``tessera_hessian.HESSIAN_IDENTITY_FIELDS`` derives the same
#: triple from ``tessera.export.HESSIAN_IDENTITY`` and
#: ``test_the_priced_input_triple_matches_tesseras_roster`` pins the two
#: together.
PRICED_HESSIAN_IDENTITY_FIELDS = ("text_sha256", "fit_tokens", "fit_ids_sha256")

#: The capture-context roster used only where the running Tessera does not
#: publish ``CAPTURE_CONTEXT``: the pinned development Tessera (1221d2a)
#: predates the constant, and this gate must refuse on a machine that can read
#: the payload without importing ``tessera`` at all.  **Copied from tessera
#: 0.1.0 at release 3efd690** (``src/tessera/export.py:244``), and this is the
#: ONE place the roster is typed -- a second spelling of a seal's key set is
#: how the seal goes vacuous (RobTand/prismaquant#216).
_CAPTURE_CONTEXT_FALLBACK = ("model", "seqlen", "source")

#: Names for where :data:`CAPTURE_CONTEXT_FIELDS` was read, so a refusal can
#: say whether the digest covered Tessera's own roster or the copied one.
_CAPTURE_CONTEXT_FROM_TESSERA = "tessera.export.CAPTURE_CONTEXT"
_CAPTURE_CONTEXT_FROM_FALLBACK = (
    "prismaquant.tessera_export_lane._CAPTURE_CONTEXT_FALLBACK "
    "(copied from tessera 0.1.0 release 3efd690)")


def _tessera_capture_context() -> "tuple[str, ...] | None":
    """``tessera.export.CAPTURE_CONTEXT``, or None where the running Tessera
    predates the constant (the pinned 1221d2a does) or is not importable."""
    try:
        from tessera.export import CAPTURE_CONTEXT
    except ImportError:
        return None
    return tuple(CAPTURE_CONTEXT)


def _capture_context_fields() -> "tuple[tuple[str, ...], str]":
    """The capture-context roster this digest covers, and where it was read.

    Read from the installed Tessera where it publishes the constant, exactly
    as ``tessera_hessian.HESSIAN_IDENTITY_FIELDS`` reads the identity triple
    from ``tessera.export.HESSIAN_IDENTITY`` -- the roster belongs to the code
    that owns the seal, and typing a second copy of it is how the two rules
    drift apart unnoticed.  Where the constant is absent the one documented
    fallback above is used and named, because such a pin also has no
    ``ActivationSource.capture_sha256`` and the runtime cross-check cannot see
    the difference (RobTand/prismaquant#216).
    """
    published = _tessera_capture_context()
    if published is None:
        return _CAPTURE_CONTEXT_FALLBACK, _CAPTURE_CONTEXT_FROM_FALLBACK
    return published, _CAPTURE_CONTEXT_FROM_TESSERA


#: The capture-context fields Tessera's seal covers beside the triple
#: (``tessera.export.CAPTURE_CONTEXT``): two captures of one token prefix
#: differ only here when the sequence layout differs (tessera#214).  Read from
#: Tessera rather than typed, and :func:`_require_capture_context_roster`
#: refuses when what was read has since drifted from what Tessera publishes.
CAPTURE_CONTEXT_FIELDS, CAPTURE_CONTEXT_FIELDS_SOURCE = _capture_context_fields()

#: The schema string sealed into the digest, Tessera's own spelling.
HESSIAN_CAPTURE_SHA256_SCHEMA = "tessera.hessian_capture.v1"


def _require_capture_context_roster() -> None:
    """Refuse a digest whose capture-context roster is not the running
    Tessera's.

    :data:`CAPTURE_CONTEXT_FIELDS` is resolved once at import; this reads the
    constant live and compares, so a roster that has since moved -- a Tessera
    swapped under a long-lived process, an edited fallback, a pin whose
    ``CAPTURE_CONTEXT`` grew a field this copy lacks -- refuses by name here
    instead of digesting under the wrong rule.  It is the half of the drift
    guard that does **not** need ``ActivationSource.capture_sha256``: at a pin
    that predates the seal (1221d2a) :func:`_crosscheck_capture_seal` returns
    None and compares nothing, and two captures differing only in a field this
    roster lacks would digest identically -- binding an allocation to a
    capture that did not price it, which is exactly the silent state
    RobTand/prismaquant#204 was opened to close (#216).
    """
    published = _tessera_capture_context()
    if published is None or published == tuple(CAPTURE_CONTEXT_FIELDS):
        return
    ours = tuple(CAPTURE_CONTEXT_FIELDS)
    missing = tuple(f for f in published if f not in ours)
    extra = tuple(f for f in ours if f not in published)
    raise TesseraExportLaneError(
        f"PrismaQuant digests the capture context under {ours} "
        f"({CAPTURE_CONTEXT_FIELDS_SOURCE}) but tessera.export."
        f"CAPTURE_CONTEXT names {published} "
        f"(missing here: {missing or '()'}; not in Tessera: {extra or '()'}). "
        "The two seal rules cover different provenance, so two captures that "
        "differ only in a field this roster lacks digest identically and an "
        "allocation binds to a capture that did not price it. No allocation "
        "can be bound against this Tessera until the rosters agree: upgrade "
        "PrismaQuant to a Tessera-derived roster, or pin the Tessera whose "
        "CAPTURE_CONTEXT this digest was written against.")


def hessian_capture_sha256(hessians: "Mapping[str, Any]",
                           provenance: "Mapping[str, Any]") -> str:
    """The content digest that binds an allocation to one Hessian capture.

    The identity triple names the token draw, not the Hessian: two captures of
    one draw with different ``H`` (a different sequence layout, a different
    model revision, a corrupted or rewritten payload) carry the same triple
    and encode different bytes at the same format name.  This digest tells
    them apart.  It is **Tessera's own rule**, ``tessera.export.
    ActivationSource.capture_sha256`` at release e78959e, reimplemented here
    with torch alone because the pinned development Tessera (1221d2a) predates
    it and the gate must refuse on a machine that can read the payload
    without importing the ``tessera`` package:

    ``sha256(json.dumps({"schema": "tessera.hessian_capture.v1", "identity":
    {triple + capture context, via .get}}, sort_keys=True, default=str))``,
    then for every unit name in sorted order ``b"\\0" + name + b"\\0"`` and the
    hex of ``sha256(json.dumps({"dtype", "shape"}, sort_keys=True) + b"\\0" +
    contiguous bytes)`` of its ``H`` (``cached_unit.tensor_identity``,
    ``sha256.dtype_shape_contiguous.v1``).

    Where the running Tessera publishes ``capture_sha256`` the gate computes
    both and refuses on disagreement, so a drift in either rule is a refusal
    here rather than a silent divergence
    (``test_the_digest_rule_is_tesseras_capture_seal``).  Where it does not,
    the roster half of that drift is still caught:
    :func:`_require_capture_context_roster` refuses before a byte is digested
    if ``tessera.export.CAPTURE_CONTEXT`` is not the roster covered below.
    """
    from .tensor_digests import tensor_host_bytes

    _require_capture_context_roster()
    if _is_hessian_reference(hessians):
        from tessera.hessian_capture import capture_sha256_from_units
        hessians.require_provenance(provenance)
        return capture_sha256_from_units(provenance, hessians.committed_units())
    identity = {field: provenance.get(field)
                for field in PRICED_HESSIAN_IDENTITY_FIELDS}
    identity.update({field: provenance.get(field)
                     for field in CAPTURE_CONTEXT_FIELDS})
    digest = IncrementalSha256()
    digest.update(json.dumps({"schema": HESSIAN_CAPTURE_SHA256_SCHEMA,
                              "identity": identity},
                             sort_keys=True, default=str).encode())
    for name in sorted(hessians):
        value = hessians[name].detach().cpu().contiguous()
        unit = IncrementalSha256()
        unit.update(json.dumps({"dtype": str(value.dtype),
                                "shape": list(value.shape)},
                               sort_keys=True).encode())
        unit.update(b"\0")
        unit.update(tensor_host_bytes(value))
        digest.update(b"\0" + name.encode() + b"\0")
        digest.update(unit.hexdigest().encode())
    return digest.hexdigest()


def _tessera_capture_seal(hessians, provenance) -> "str | None":
    """Tessera's own ``capture_sha256`` of the same payload, or None where the
    running Tessera predates the seal (the pinned 1221d2a does)."""
    try:
        from tessera.export import ActivationSource
    except ImportError:
        return None
    if not hasattr(ActivationSource, "capture_sha256"):
        return None
    try:
        source = ActivationSource(hessians=hessians, provenance=dict(provenance))
        return str(source.capture_sha256())
    except Exception as exc:  # tessera's GrammarError has no stable import
        raise TesseraExportLaneError(
            f"tessera.export.ActivationSource refuses this capture: {exc}"
        ) from exc


def _is_hessian_reference(value):
    if isinstance(value, dict):
        return False
    try:
        from tessera import hessian_capture as reader
    except ImportError:
        return False
    types = (reader.ReferenceHessians,)
    collection = getattr(reader, 'ReferenceHessianCollection', None)
    if collection is not None:
        types += (collection,)
    return isinstance(value, types)


def _bound_hessian_capture(hessian_path: Path) -> tuple:
    """``(hessians, provenance, capture_sha256)`` of the payload itself.

    Until RobTand/prismaquant#204 this read ``<capture>.provenance.json``
    first and touched the payload only when there was none -- but Tessera's
    ``ActivationSource.from_capture`` never reads the sidecar, so the gate
    compared the allocation against a file the encode ignores.  The identity
    is now read from the ``.pt`` the exporter loads, and its content is
    digested (:func:`hessian_capture_sha256`).  A sidecar, when present, must
    carry ``capture_sha256`` equal to that digest: the campaign writes it so
    (``tessera_campaign.write_export_inputs``), and a sidecar that seals a
    different payload -- stale, or written before the seal existed -- is
    refused by name rather than read.
    """
    import torch

    if str(hessian_path).endswith('.references.json'):
        from .tessera_calibration_cache import open_hessian_reference
        owner = open_hessian_reference(hessian_path)
        try:
            return owner, owner.provenance, hessian_capture_sha256(owner, owner.provenance)
        except BaseException:
            owner.close()
            raise
    payload = torch.load(str(hessian_path), map_location="cpu",
                         weights_only=False)
    hessians = payload.get("H") if isinstance(payload, Mapping) else None
    if not isinstance(hessians, Mapping) or not all(
            hasattr(h, "detach") for h in hessians.values()):
        raise TesseraExportLaneError(
            f"--hessian {hessian_path} carries no 'H' mapping of unit -> "
            "tensor; a capture payload is {'H': {unit: [cols, cols]}, "
            "'provenance': {...}} and nothing else can be bound to the "
            "allocation")
    provenance = payload.get("provenance")
    if not isinstance(provenance, Mapping):
        raise TesseraExportLaneError(
            f"--hessian {hessian_path} carries no provenance block; a capture "
            "whose identity cannot be read cannot be bound to the allocation")
    digest = hessian_capture_sha256(hessians, provenance)
    sidecar = hessian_path.with_name(hessian_path.name + ".provenance.json")
    if sidecar.is_file():
        loaded = json.loads(sidecar.read_text(encoding="utf-8"))
        sealed = loaded.get("capture_sha256") if isinstance(loaded, Mapping) \
            else None
        if sealed != digest:
            raise TesseraExportLaneError(
                f"{sidecar} does not seal the payload beside it (sidecar "
                f"capture_sha256={sealed!r}, payload={digest}). Tessera's "
                "exporter reads only the payload, so a sidecar that describes "
                "something else is a stale or pre-#204 record: re-run the "
                "campaign, which writes both files sealed together, or delete "
                "the sidecar and let the gate read the payload alone."
            )
    return hessians, provenance, digest


def _mtp_hessian_collection_proof(config, metadata, selected, block, owner):
    """Bind an MTP choice and the body seal to disjoint producer H children.

    The body allocation keeps its original H stamp. The MTP cost's exact
    M6→M4→M3 anchors and selected receipts name their original child seals.
    Tessera's collection reader proves the child rosters and union commitment;
    this gate matches every selected unit back to its own priced child without
    loading H payloads or rewriting a cached-unit identity.
    """
    selection = metadata.get('mtp_selection')
    if not isinstance(selection, Mapping):
        return None
    chosen = selection.get('rung_by_group', {})
    if not isinstance(chosen, Mapping) or not any(
            isinstance(fmt, str) and fmt.startswith('TESSERA_') for fmt in chosen.values()):
        return None
    from tessera import hessian_capture as reader
    from .glm_mtp_selection import (_bound_payload, backfill_mtp_selection_wires,
                                    WIRE_BINDING_SCHEMA)
    from .tessera_reuse_authority import CANONICAL_CAPTURE

    collection_type = getattr(reader, 'ReferenceHessianCollection', None)
    if collection_type is None or not isinstance(owner, collection_type):
        raise TesseraExportLaneError('selected MTP wires require a Hessian reference collection')
    if selection.get('mtp_expert_wire_binding_schema') != WIRE_BINDING_SCHEMA:
        raise TesseraExportLaneError('selected MTP wires carry no bound M3 priced receipts')
    expected = backfill_mtp_selection_wires(config, selection['cost_path'])[
        '__prismaquant__']['mtp_selection']
    fields = ('mtp_joint_cost_sha256', 'mtp_expert_projection', 'mtp_expert_wires',
              'mtp_expert_wire_roots', 'mtp_expert_source_bindings',
              'mtp_expert_wire_binding_schema')
    if any(selection.get(field) != expected[field] for field in fields):
        raise TesseraExportLaneError('selected MTP receipts differ from their bound M6→M4→M3 cost')
    mtp_receipts = selection['mtp_expert_wires']
    if not mtp_receipts or not set(mtp_receipts) <= set(selected):
        raise TesseraExportLaneError('selected MTP receipt roster is empty or unselected')
    references = owner.binding()['references']
    children, by_unit = [], {}
    for reference in references:
        with reader.ReferenceHessians(reference['path'], canonical_capture=CANONICAL_CAPTURE) as child:
            if (child.document_sha256 != reference['sha256'] or
                    child.binding() != reference['binding']):
                raise TesseraExportLaneError('Hessian collection child binding changed')
            # open_hessian_reference checked the PrismaQuant capture runtime
            # for each held child. The exact descriptor binding above and
            # owner.require_current below fence this second metadata view.
            commitments = child.committed_units()
            capture = reader.capture_sha256_from_units(child.provenance, commitments)
            info = {'path': reference['path'], 'sha256': reference['sha256'],
                    'binding': reference['binding'], 'capture_sha256': capture,
                    'units': len(commitments)}
            children.append(info)
            for name in commitments:
                if name in by_unit:
                    raise TesseraExportLaneError(f'Hessian collection overlaps on {name}')
                by_unit[name] = info
    body = [child for child in children if
            child['binding'] == block.get('reference_binding') and
            child['capture_sha256'] == block.get('capture_sha256')]
    if len(body) != 1:
        raise TesseraExportLaneError('Hessian collection has no unique body priced child')
    body_units = set(selected) - set(mtp_receipts)
    if any(by_unit.get(name) is not body[0] for name in body_units):
        raise TesseraExportLaneError('body selected unit has no original priced Hessian child')
    m3_sources = {}
    source_seals = {name: body[0]['capture_sha256'] for name in body_units}
    for name, record in mtp_receipts.items():
        child = by_unit.get(name)
        if child is None or child is body[0]:
            raise TesseraExportLaneError(f'{name}: selected MTP H has no disjoint child')
        ref = selection['mtp_expert_source_bindings'][name]['m3']
        key = (ref['path'], ref['sha256'])
        if key not in m3_sources:
            m3_sources[key] = _bound_payload(ref, label='selected MTP M3 price')
        m3 = m3_sources[key]
        priced_h = m3.get('provenance', {}).get('hessian', {})
        if (priced_h.get('capture_path') != child['path'] or
                priced_h.get('capture_sha256') != child['capture_sha256'] or
                priced_h.get('reference_binding') != child['binding']):
            raise TesseraExportLaneError(f'{name}: M3 Hessian child differs from priced capture')
        fmt = selected[name]
        row_h = m3.get('costs', {}).get(name, {}).get(fmt, {}).get('hessian_identity', {})
        if (row_h.get('applied') is not True or
                row_h.get('capture_sha256') != child['capture_sha256'] or
                row_h.get('reference_binding') != child['binding'] or
                record.get('identity', {}).get('calibration', {}).get('hessian') !=
                owner.commitment(name)):
            raise TesseraExportLaneError(f'{name}: selected receipt H differs from priced child')
        source_seals[name] = child['capture_sha256']
    owner.require_current()
    return {'binding': owner.binding(), 'capture_sha256':
            hessian_capture_sha256(owner, owner.provenance),
            'unit_capture_sha256': dict(sorted(source_seals.items())),
            'children': children}


def _crosscheck_capture_seal(hessian_path, hessians, provenance,
                             digest) -> "str | None":
    """Refuse when Tessera's own seal of the payload is not ours; the name of
    the rule cross-checked, or None where the running Tessera has none."""
    producer = _tessera_capture_seal(hessians, provenance)
    if producer is None:
        return None
    if producer != digest:
        raise TesseraExportLaneError(
            f"--hessian {hessian_path}: PrismaQuant's hessian_capture_sha256 "
            f"({digest}) disagrees with tessera.export.ActivationSource."
            f"capture_sha256 ({producer}) for the same payload. The two "
            "digest rules have drifted and no allocation can be bound "
            "against this Tessera until they agree.")
    return "tessera.export.ActivationSource.capture_sha256"


def require_priced_export_inputs(
        assignment_path: str | Path, *, hessian_path: str | Path | None = None,
        input_scales_path: str | Path | None = None) -> dict:
    """Refuse an export whose priced inputs are not the supplied inputs.

    The allocation was priced by the campaign under two inputs the external
    exporter must be handed back, or the artifact built is not the artifact
    priced (RobTand/prismaquant#193):

    * **The Hessian.**  The encoder's shipping default is activation-aware;
      an allocation whose ``tessera_hessian`` metadata says ``supplied: true``
      names bytes shaped by a specific ``XᵀX`` capture, and the exporter's
      ``--hessian`` must carry that capture -- checked by the identity triple
      the allocation records (#195's canonical stamp) AND by the content
      digest of the payload (#204's ``capture_sha256``,
      :func:`hessian_capture_sha256`) against the ``.pt`` the exporter loads,
      never against a sidecar it does not read.  ``supplied: false`` is the
      deliberate weights-only price, and handing the exporter a Hessian then
      ships bytes the allocation never priced -- refused in that direction
      too.  An allocation that declares neither is ambiguous and fails closed
      (AGENTS.md principle 2); one that carries the triple but no digest is
      unbound and refused by name, never read as "any capture of this draw".

    * **The static activation scales.**  Every selected rung whose route
      executes a static activation contract was priced under a calibrated
      ``input_global_scale``, and the exporter refuses such routes without
      ``--input-scales`` -- but only after encoding everything else.  This
      gate requires the file, every selected such unit's key in it, and (#204)
      that the VALUE under each key is the value the allocation's
      ``tessera_activation_static_scales`` block says priced that unit,
      before a single unit is encoded.  Which rungs those are is the registry
      row's answer, not its name's (#221).
    """
    from .footprint import _read_safetensors_header
    from .layer_config import canonicalize_assignment, layer_config_entries, layer_config_metadata
    from .nvfp4_activation_contract import (
        is_routed_expert_projection_name, routed_expert_scale_group,
    )
    from .tessera_formats import (
        parse_tessera_format_name, route_static_activation_contract,
        tessera_serving_route, tessera_wire_recipe,
    )
    from .activation_operators import (
        activation_quant_method, candidate_activation, checkpoint_method,
        requires_input_global_scale, resolve_activation_contract,
    )

    from .tessera_expert_projection import (
        POPULATION_KEY, PROJECTION_KEY, ExpertProjectionError,
        carried_units, expand_stack_decision_assignment,
    )
    config = json.loads(Path(assignment_path).read_text())
    assignment = canonicalize_assignment(layer_config_entries(config, where=str(assignment_path)))
    # The names the allocation stamped, before any stack expansion: a
    # per-unit seal map (#1270) is keyed by the cost table's own names.
    stamped_names = {name for name, fmt in assignment.items()
                     if str(fmt).startswith("TESSERA_")}
    metadata = layer_config_metadata(config)
    population = metadata.get(POPULATION_KEY)
    if isinstance(population, Mapping) and population.get("stack_decisions"):
        try:
            _source, units, stack_of = carried_units(metadata.get(PROJECTION_KEY))
            assignment, _owners = expand_stack_decision_assignment(
                assignment, population, units=units, stack_of=stack_of)
        except ExpertProjectionError as exc:
            raise TesseraExportLaneError(f"expert projection: {exc}") from exc
    selected = {name: fmt for name, fmt in assignment.items()
                if fmt.startswith("TESSERA_")}
    report = {
        "hessian_required": False, "hessian": None,
        "hessian_capture_sha256": None, "hessian_capture_seal_crosscheck": None,
        "input_scales_required": False, "input_scales": None,
        "static_activation_contract_units": 0,
        "input_scales_bound_units": 0,
        "input_global_scales": {},
        # ``None`` means "this preflight asked and there were no static-contract
        # units", never "the policy is the default".  A legacy value carrying a
        # full-E4M3 label is a scale nothing served (#624).
        "input_global_scale_policy": None,
    }
    if not selected:
        return report

    block = metadata.get("tessera_hessian")
    if not isinstance(block, Mapping) or not isinstance(
            block.get("supplied"), bool):
        raise TesseraExportLaneError(
            "the allocation selects Tessera units but its metadata declares "
            "no tessera_hessian pricing state (supplied: true|false). Whether "
            "these bytes were priced H-aware is not recoverable from the "
            "weights, and an ambiguous allocation fails closed: re-allocate "
            "from a campaign cost table, which stamps the block."
        )
    if block["supplied"]:
        report["hessian_required"] = True
        if hessian_path is None:
            raise TesseraExportLaneError(
                "the allocation was priced H-aware (tessera_hessian.supplied "
                "= true) and no --hessian capture was supplied. The exporter "
                "would encode weights-only without refusing, shipping bytes "
                "the allocation did not price. Pass TESSERA_HESSIAN= the "
                "campaign's hessian_capture.pt (written beside its "
                "--cache-dir), or re-allocate from a --hessian off table to "
                "price weights-only deliberately."
            )
        hessian_path = Path(hessian_path)
        if not hessian_path.is_file():
            raise TesseraExportLaneError(
                f"--hessian {hessian_path} does not exist")
        expected = {field: block.get(field)
                    for field in PRICED_HESSIAN_IDENTITY_FIELDS}
        if any(value is None for value in expected.values()):
            raise TesseraExportLaneError(
                "the allocation's tessera_hessian block carries no required "
                f"identity triple ({sorted(expected)}), so no capture can be "
                "bound to it. This allocation came from a pre-triple cost "
                "table; rebuild the cost table with the current campaign and "
                "re-allocate."
            )
        priced_digest = block.get("capture_sha256")
        if not isinstance(priced_digest, str) or not priced_digest:
            raise TesseraExportLaneError(
                "the allocation's tessera_hessian block carries no "
                "capture_sha256, so the capture that priced it is unbound: "
                "the identity triple names the token draw, not the Hessian "
                "content, and two captures of one draw can encode different "
                "bytes. This allocation came from a pre-#204 cost table; "
                "re-run the campaign (its rows now carry the digest of the "
                "capture it writes) and re-allocate."
            )
        hessians, identity, digest = _bound_hessian_capture(hessian_path)
        reference_binding = hessians.binding() if _is_hessian_reference(hessians) else None
        try:
            composite = _mtp_hessian_collection_proof(
                config, metadata, selected, block, hessians)
        except BaseException:
            if _is_hessian_reference(hessians):
                hessians.close()
            raise
        priced_digest = (composite['capture_sha256'] if composite is not None else
                         block.get('capture_sha256'))
        expected_binding = composite['binding'] if composite is not None else block.get('reference_binding')
        if reference_binding != expected_binding:
            if _is_hessian_reference(hessians):
                hessians.close()
            raise TesseraExportLaneError('canonical Hessian reference binding differs from the allocation')
        if reference_binding is not None:
            if not set(selected) <= set(hessians):
                hessians.close()
                raise TesseraExportLaneError('canonical Hessian commitments do not cover every selected unit')
            report.update(hessian_reference_binding=reference_binding,
                          hessian_payload_verification='deferred_to_consumption', hessian_verified_units=[])
        # Units the allocation priced under another reference file's seal over
        # the same per-unit H (RobTand/prismaquant#1270). The allocation-time
        # gate proved this file commits the same digest for each of them, and
        # the reader authenticates every consumed tensor against that
        # commitment, so the encoder reads exactly the H that priced them.
        # Export checks only that the claim is well formed; completeness is
        # the allocator's, which holds the cost table this gate does not.
        rebound = (composite['unit_capture_sha256'] if composite is not None else
                   block.get('unit_capture_sha256'))
        if rebound is not None:
            problem = None
            if reference_binding is None:
                problem = ('names units priced under another capture, which only '
                           'a canonical Hessian reference can bind')
            elif not isinstance(rebound, Mapping):
                problem = 'is not a mapping of unit to capture_sha256'
            elif not set(rebound) <= set(selected) | stamped_names:
                problem = ('names units the allocation does not select: '
                           + ', '.join(sorted(set(rebound) - set(selected)
                                              - stamped_names)[:5]))
            elif not all(isinstance(value, str) and len(value) == 64
                         and all(c in '0123456789abcdef' for c in value)
                         and value != priced_digest for value in rebound.values()):
                problem = ("carries a value that is not another capture's "
                           'SHA-256')
            if problem is not None:
                if _is_hessian_reference(hessians):
                    hessians.close()
                raise TesseraExportLaneError(
                    'the allocation\'s tessera_hessian.unit_capture_sha256 ' + problem)
            report['hessian_unit_capture_sha256'] = dict(sorted(rebound.items()))
        try:
            role = identity.get("hessian_role")
            if role is not None and role != "fit":
                raise TesseraExportLaneError(
                    f"--hessian {hessian_path} is a {role!r} capture and must "
                    "not shape bytes")
            mismatched = {
                field: (identity.get(field), value)
                for field, value in expected.items()
                if identity.get(field) != value
            }
            if mismatched:
                raise TesseraExportLaneError(
                    f"--hessian {hessian_path} is not the capture that priced "
                    "this allocation: "
                    + "; ".join(
                        f"{field}: capture={got!r} != allocation={want!r}"
                        for field, (got, want) in sorted(mismatched.items()))
                    + ". An encode against a different Hessian ships bytes the "
                      "allocation did not price; hand the campaign's own capture "
                      "or re-allocate."
                )
            if digest != priced_digest:
                raise TesseraExportLaneError(
                    f"--hessian {hessian_path} is not the capture that priced "
                    f"this allocation: capture_sha256 payload={digest} != "
                    f"allocation={priced_digest}. Its identity triple agrees, so "
                    "this is the same token draw over different Hessian content "
                    "or capture context (model, seqlen, source) -- a rewritten, "
                    "re-captured or corrupted payload. An encode against it ships "
                    "bytes the allocation did not price; hand the campaign's own "
                    "capture or re-allocate."
                )
            report["hessian"] = str(hessian_path)
            report["hessian_capture_sha256"] = digest
            report["hessian_capture_seal_crosscheck"] = _crosscheck_capture_seal(
                hessian_path, hessians, identity, digest)
        finally:
            if _is_hessian_reference(hessians):
                hessians.close()
    elif hessian_path is not None:
        raise TesseraExportLaneError(
            "the allocation was priced weights-only (tessera_hessian."
            "supplied = false) but --hessian was supplied. An H-aware encode "
            "of a weights-only-priced allocation ships bytes the allocation "
            "did not price -- the same drift in the other direction. Drop "
            "the flag, or re-price with --hessian require."
        )

    static_contract_units, operators = [], set()
    for name, fmt in sorted(selected.items()):
        parsed = parse_tessera_format_name(fmt)
        if parsed is None:
            raise TesseraExportLaneError(
                f"{name}: {fmt!r} is not a Tessera format name")
        family, rung = parsed
        operator = resolve_activation_contract(family.name, candidate_activation(fmt))
        operators.add(operator)
        if requires_input_global_scale(operator) or (
            activation_quant_method(operator) == "tessera"
            and route_static_activation_contract(
                tessera_serving_route(family, tessera_wire_recipe(family, rung), rung)
            ) is not None
        ):
            static_contract_units.append(name)
    report["quant_method"] = checkpoint_method(operators)
    report["static_activation_contract_units"] = len(static_contract_units)
    if static_contract_units:
        report["input_scales_required"] = True
        if input_scales_path is None:
            raise TesseraExportLaneError(
                f"{len(static_contract_units)} selected unit(s) execute a "
                "static activation contract (first: "
                + static_contract_units[0] + ") and no "
                "--input-scales file was supplied. The exporter requires one "
                "input_global_scale per such module and would refuse -- after "
                "encoding everything else. Pass TESSERA_INPUT_SCALES= the "
                "campaign's input_scales.safetensors (written beside its "
                "--cache-dir), whose values are the scales the costs were "
                "priced under."
            )
        # The allocation's own record of what priced each unit comes before
        # the file: an allocation with nothing to compare against is unbound,
        # and a file that merely has the key is exactly what #204 refused to
        # keep accepting.
        priced_block = metadata.get("tessera_activation_static_scales")
        priced_units = priced_block.get("units") if isinstance(
            priced_block, Mapping) else None
        if not isinstance(priced_units, Mapping):
            raise TesseraExportLaneError(
                f"{len(static_contract_units)} selected unit(s) execute a "
                "static activation contract but the allocation's metadata "
                "carries no tessera_activation_static_scales block, so the "
                "input_global_scale each was priced under is unbound and "
                "the file's values cannot be checked. This allocation came "
                "from a pre-#204 allocator; re-allocate from the campaign's "
                "cost table, whose rows carry the priced scale."
            )
        unpriced = [name for name in static_contract_units
                    if not isinstance(priced_units.get(name), (int, float))
                    or isinstance(priced_units.get(name), bool)]
        if unpriced:
            raise TesseraExportLaneError(
                "the allocation priced no input_global_scale for selected "
                f"unit(s) {unpriced[:5]}{'...' if len(unpriced) > 5 else ''}"
                " (tessera_activation_static_scales.units has no numeric "
                "value for them); a static-contract unit whose priced scale "
                "is unknown cannot be bound to any file. Re-run the campaign "
                "so every static-contract row carries its scale, and "
                "re-allocate."
            )
        input_scales_path = Path(input_scales_path)
        if not input_scales_path.is_file():
            raise TesseraExportLaneError(
                f"--input-scales {input_scales_path} does not exist")
        header = _read_safetensors_header(str(input_scales_path))
        missing = [name for name in static_contract_units
                   if f"{name}.input_global_scale" not in header]
        if missing:
            raise TesseraExportLaneError(
                f"--input-scales {input_scales_path} carries no "
                "input_global_scale for selected static-contract unit(s) "
                f"{missing[:5]}{'...' if len(missing) > 5 else ''}; the "
                "exporter's fused join cannot invent a member's scale, and a "
                "partial file exports a module the costs did not price."
            )
        from safetensors import safe_open

        with safe_open(str(input_scales_path), framework="pt",
                       device="cpu") as handle:
            for name in static_contract_units:
                tensor = handle.get_tensor(f"{name}.input_global_scale")
                if tensor.numel() != 1:
                    raise TesseraExportLaneError(
                        f"--input-scales {input_scales_path}: "
                        f"{name}.input_global_scale has shape "
                        f"{list(tensor.shape)}; a static activation contract "
                        "reads one scalar per unit and nothing else can be "
                        "compared with the priced scale."
                    )
                served = float(tensor.reshape(-1)[0].item())
                # The campaign prices and writes the F32-rounded scalar; the
                # comparison is between the F32 the file carries and the F32
                # of what the row says priced it, exactly.
                try:
                    priced = struct.unpack(
                        "<f", struct.pack("<f", float(priced_units[name])))[0]
                except (OverflowError, struct.error) as exc:
                    raise TesseraExportLaneError(
                        f"the allocation's priced input_global_scale for "
                        f"{name} ({priced_units[name]!r}) is not an F32 "
                        "scalar and cannot have priced any served unit"
                    ) from exc
                if served != priced:
                    raise TesseraExportLaneError(
                        f"--input-scales {input_scales_path}: "
                        f"{name}.input_global_scale = {served!r} but the "
                        f"allocation priced {priced!r} for {name}. The "
                        "served activation quantisation is a function of this "
                        "scalar, so this file exports a unit the costs did not "
                        "price; hand the campaign's own input_scales."
                        "safetensors (written beside its --cache-dir with the "
                        "capture) or re-allocate from a table priced under "
                        "this file."
                    )
                report["input_global_scales"][name + ".input_global_scale"] = priced
        report["input_scales"] = str(input_scales_path)
        report["input_scales_bound_units"] = len(static_contract_units)
        report["input_global_scale_policy"] = _require_input_global_scale_policy(
            header, priced_block, input_scales_path=input_scales_path)
        # Per-expert routed static scales are priced one per expert; the routed
        # stage they would execute on takes one per (module, stage).  Such an
        # allocation must declare which grouping its scales carry, and a
        # per-expert name that resolves to no group is refused, never read as
        # dense (#624).  Only the NVFP4 registry row carries a static contract,
        # so A8/A16/E4M3 units never reach this; dense names never match.
        routed_units = [name for name in static_contract_units
                        if is_routed_expert_projection_name(name)]
        ungrouped = [name for name in routed_units
                     if routed_expert_scale_group(name) is None]
        if ungrouped:
            raise TesseraExportLaneError(
                f"selected static-contract unit(s) {ungrouped[:5]}"
                f"{'...' if len(ungrouped) > 5 else ''} have the per-expert "
                "routed spelling but resolve to no routed-MoE (module, stage) "
                "group, so the activation scale they would execute under is "
                "unknown (RobTand/prismaquant#624).")
        if routed_units:
            _require_routed_scale_grouping_declaration(
                priced_block.get("activation_scale_grouping"),
                routed_units=routed_units, report=report,
                served_activation_policy=priced_block.get("served_activation_policy"),
                priced_units=priced_units, selected=selected,
                scale_formula=priced_block.get("input_global_scale_policy"))
    return report


def _require_input_global_scale_policy(header, priced_block, *,
                                      input_scales_path) -> str:
    """The one ``input_global_scale`` policy the file and the allocation agree on.

    The value check above binds the ARITHMETIC: the F32 scalar the exporter
    writes is the F32 scalar the costs were priced against.  It cannot bind the
    FORMULA, because a scale alone does not say which numerator produced it --
    ``6/amax`` (``legacy_6_over_calibration_amax.v1``) and ``448*6/amax``
    (``full_e4m3_range_448x6_over_calibration_amax.v1``) are the same tensor
    shape carrying different headroom, and the pinned runtime executes whichever
    it is handed: its attested table publishes the block-scale arithmetic around
    ``G`` (underflow to zero at ``block_amax/6*G = 2**-10``, saturation at 448)
    and no policy for ``G`` itself.  So the label is the producer's claim, and
    until now it travelled only in the campaign's own files and was dropped
    before the artifact: a reader holding the checkpoint had to chase an
    absolute path on a shared mount to learn which of two policies priced it.

    Two stamps must therefore agree and both must exist:

    * the scale file's own ``__metadata__`` (written by
      ``tessera_campaign.write_export_inputs`` beside the values), and
    * the allocation's ``tessera_activation_static_scales.
      input_global_scale_policy`` (stamped by ``joint_served_activation.
      priced_static_scales`` from the cost table's provenance).

    An ABSENT stamp on either side is refused, not defaulted: the two policies
    differ by 448x and "nobody said" is not "legacy".  The value returned lands
    on the export report, the build anchor and the ship record, so the artifact
    states its own policy (RobTand/prismaquant#624).
    """
    from .nvfp4_activation_contract import (
        INPUT_GLOBAL_SCALE_POLICY_METADATA_KEY,
        NVFP4_INPUT_GLOBAL_SCALE_POLICIES,
        resolve_input_global_scale_policy,
    )

    metadata = header.get("__metadata__")
    served = (metadata.get(INPUT_GLOBAL_SCALE_POLICY_METADATA_KEY)
              if isinstance(metadata, Mapping) else None)
    if served is None:
        raise TesseraExportLaneError(
            f"--input-scales {input_scales_path} carries no "
            f"__metadata__[{INPUT_GLOBAL_SCALE_POLICY_METADATA_KEY!r}], so the "
            "formula behind its scalars is unknown. 6/amax and 448*6/amax are "
            "the same tensor with 448x different serve-time block-scale "
            "headroom, and a file that does not say which it is cannot be "
            "stamped onto the artifact. Hand the campaign's own "
            "input_scales.safetensors (tessera_campaign.write_export_inputs "
            "labels it)."
        )
    declared = priced_block.get("input_global_scale_policy") if isinstance(
        priced_block, Mapping) else None
    if declared is None:
        raise TesseraExportLaneError(
            "the allocation's tessera_activation_static_scales block declares "
            "no input_global_scale_policy, so the formula its priced scalars "
            "came out of is unbound and the file's label has nothing to be "
            "checked against. Re-allocate: the allocator stamps the cost "
            "table's own provenance.activation_static_scales.policy "
            "(RobTand/prismaquant#624)."
        )
    for value, where in ((served, f"--input-scales {input_scales_path}"),
                         (declared, "the allocation")):
        if value not in NVFP4_INPUT_GLOBAL_SCALE_POLICIES:
            raise TesseraExportLaneError(
                f"{where} names input_global_scale policy {value!r}, which is "
                f"not one of {sorted(NVFP4_INPUT_GLOBAL_SCALE_POLICIES)}")
    canonical = resolve_input_global_scale_policy(declared)
    if resolve_input_global_scale_policy(served) != canonical:
        raise TesseraExportLaneError(
            f"--input-scales {input_scales_path} is labelled "
            f"{served!r} but the allocation priced under {declared!r}. The "
            "two differ by 448x in serve-time block-scale headroom, so one of "
            "these two records is wrong about the artifact -- exporting would "
            "stamp a policy onto the ship record that did not price these "
            "costs (RobTand/prismaquant#624)."
        )
    return canonical


def _require_routed_scale_grouping_declaration(grouping, *, routed_units,
                                              report: dict, served_activation_policy=None,
                                              priced_units=None, selected=None, scale_formula=None) -> None:
    """Require the original declaration or an independently verified served policy.

    The campaign prices one static ``input_global_scale`` per expert
    projection.  The routed stage these units would execute on takes one scale
    per ``(module, stage)``: the minimum of the group, w13 and w2 separately.
    That statement is scoped to vLLM FLASHINFER_CUTLASS behind Tessera #507's
    ``nvfp4_moe_route`` (source read plus the probe receipt
    ``nvfp4_moe_oracle_probe_spark_a5424378.json``); nothing here reads it.

    * An ABSENT declaration is refused.  Omitting it is the silent
      serving-equivalence claim #624 is about.
    * ``per_unit.v1`` exports, and the report records it as not qualified.
      The export CLI copies that onto the build anchor, so the ship record
      says the artifact's A-side prices do not represent the executed scale.
    * ``executed_group.v1`` requires the complete bound served policy, exact
      group declaration, selected format/member coverage and priced fp32 scales.
      This proves pricing/input equality, not runtime qualification.
    * Other or unbound declarations are refused.
    """
    from .nvfp4_activation_contract import (
        ACTIVATION_SCALE_GROUPING_PER_UNIT, ACTIVATION_SCALE_GROUPING_EXECUTED,
        ROUTED_EXECUTED_SCALE_GROUPING_SCHEMA,
    )
    where = "tessera_activation_static_scales.activation_scale_grouping"
    if grouping is None:
        raise TesseraExportLaneError(
            f"{len(routed_units)} selected unit(s) are per-expert routed units "
            "on the static NVFP4 activation contract (first: "
            + routed_units[0] + ") and the allocation does not declare which "
            "activation-scale grouping priced them. One input_global_scale per "
            "expert is what the campaign prices; the routed stage takes one per "
            "(module, stage). Re-allocate so the priced block carries "
            f"{ACTIVATION_SCALE_GROUPING_PER_UNIT} (exported as not qualified; "
            "RobTand/prismaquant#624)."
        )
    if not isinstance(grouping, Mapping):
        raise TesseraExportLaneError(
            f"{where} must be an object, got {type(grouping).__name__}")
    if grouping.get("schema") != ROUTED_EXECUTED_SCALE_GROUPING_SCHEMA:
        raise TesseraExportLaneError(
            f"{where} schema is {grouping.get('schema')!r}; this producer "
            f"reads only {ROUTED_EXECUTED_SCALE_GROUPING_SCHEMA!r}")
    declared = grouping.get("grouping")
    if declared == ACTIVATION_SCALE_GROUPING_EXECUTED and served_activation_policy is not None:
        from .joint_served_activation import verify_policy, policy_group
        import struct
        policy = verify_policy(served_activation_policy)
        if grouping != policy["executed_grouping"]:
            raise TesseraExportLaneError("executed activation grouping differs from its verified policy")
        if scale_formula != grouping["input_global_scale_policy"]:
            raise TesseraExportLaneError("executed activation scale formula differs from its verified policy")
        for name in routed_units:
            group = policy_group(policy, name, (selected or {}).get(name))
            if group is None:
                raise TesseraExportLaneError(f"{name}: selected routed format is outside the served activation policy")
            actual = (priced_units or {}).get(name)
            expected = group[1]["input_global_scale"]
            if (isinstance(actual, bool) or not isinstance(actual, (int, float))
                    or struct.pack("<f", actual) != struct.pack("<f", expected)):
                raise TesseraExportLaneError(f"{name}: priced activation scale differs from verified executed group")
        report["activation_scale_grouping"] = ACTIVATION_SCALE_GROUPING_EXECUTED
        report["activation_scale_grouping_qualified"] = False
        report["activation_scale_grouping_routed_units"] = len(routed_units)
        report["served_activation_policy"] = dict(served_activation_policy)
        report["activation_scale_pricing_input_equality_verified"] = True
        return
    if declared != ACTIVATION_SCALE_GROUPING_PER_UNIT:
        raise TesseraExportLaneError(
            f"{where} declares grouping {declared!r}; this producer exports "
            f"only {ACTIVATION_SCALE_GROUPING_PER_UNIT!r}. The executed "
            "grouping needs rescored rows and a runtime-attested table, and "
            "neither exists (RobTand/prismaquant#624).")
    report["activation_scale_grouping"] = ACTIVATION_SCALE_GROUPING_PER_UNIT
    report["activation_scale_grouping_qualified"] = False
    report["activation_scale_grouping_routed_units"] = len(routed_units)


def _write_plan_assignment(assignment_path: str | Path, *, expected_sha256: str,
                           profile, model_path=None, admitted_head: bool = False) -> dict:
    """A producer-facing source-unit view of a verified allocation.

    The allocator's decision keys and file stay intact. This derived input
    resolves the population member map when the allocation packs decisions,
    and spells every BF16 choice ``"BF16"``, the string the producer's
    translator reads as a plain BF16 module. The allocation's own BF16 entry
    (``{"bits": 16, "data_type": "float"}``) is not in the translator's grammar
    and was refused as a quantised non-Tessera choice (PrismaQuant #1388).

    Keep explicitly selected GLM vision rungs for the producer. Record BF16
    units outside the text graph as source-precision omissions. The exporter
    copies those tensors at source precision.

    Tessera still owns conversion from layer-config entries to wire plans.
    Called after scope/wire admission.
    """
    from .cost_stage_checkpoint import atomic_write_bytes
    from .layer_config import (
        canonicalize_assignment, canonicalize_format, layer_config_entries, layer_config_metadata, strip_weight,
    )
    from .name_projection import DECLARED_OUT_OF_GRAPH, NameProjection
    from .output_head import is_lm_head_name
    from .tessera_expert_projection import (
        POPULATION_KEY, PROJECTION_KEY, ExpertProjectionError,
        carried_units, expand_stack_decision_assignment,
    )

    source_path = Path(assignment_path)
    raw = source_path.read_bytes()
    if bytes_sha256hex(raw) != expected_sha256:
        raise TesseraExportLaneError("allocation changed before export assignment projection")
    from .tessera_serving_scope import recipe_serving_metadata

    original = json.loads(raw)
    metadata = layer_config_metadata(original) | recipe_serving_metadata(original, where=str(source_path))
    population = metadata.get(POPULATION_KEY)
    raw_entries = layer_config_entries(original, where=str(source_path))
    entries = {strip_weight(name): entry for name, entry in raw_entries.items() if name != "__prismaquant__"}
    owners: dict = {}
    names = sorted(entries)
    if isinstance(population, Mapping) and population.get("stack_decisions"):
        try:
            _source, units, stack_of = carried_units(metadata.get(PROJECTION_KEY))
            expanded, owners = expand_stack_decision_assignment(
                canonicalize_assignment(raw_entries), population, units=units, stack_of=stack_of)
        except ExpertProjectionError as exc:
            raise TesseraExportLaneError(f"expert projection: {exc}") from exc
        names = sorted(expanded)

    name_projection = NameProjection(profile)
    source_dtypes = None
    if model_path is not None:
        source_dtypes = {}
        _source_unit_shapes(model_path, profile, source_dtypes=source_dtypes)
    # Compare checkpoint assignment keys in the source namespace. Profiles
    # with recipe/source rewrites may retain the default recipe body prefix.
    # Existing serving-cell/geometry validation still owns admission within
    # that root (including expert projections).
    body_root = profile.source_tensor_name(profile.body_layer_prefix() + ".")
    mtp = metadata.get('mtp_selection')
    mtp_selected = (mtp.get('mtp_expert_wires') if isinstance(mtp, Mapping) else None)
    mtp_scope = None
    if mtp_selected:
        if model_path is None:
            raise TesseraExportLaneError('MTP export assignment needs its source model')
        mtp_scope = profile.source_scope('mtp', model_path)
    vision_names = _selected_glm_vision(profile, names)
    projected: dict = {}
    outside_graph: list[str] = []
    head_names: list[str] = []
    for name in names:
        entry = entries[owners.get(name, name)]
        fmt = canonicalize_format(entry)
        if fmt == "BF16":
            if (isinstance(entry, dict)
                    and entry.get("activation_contract", "bf16_unquantized") != "bf16_unquantized"):
                raise TesseraExportLaneError("BF16 requires bf16_unquantized activation_contract")
            entry = "BF16"
        selected_vision = name in vision_names and fmt.startswith("TESSERA_")
        is_head = is_lm_head_name(name, profile)
        if is_head and fmt in ("BF16", "PASSTHROUGH") and source_dtypes is not None:
            _check_head_passthrough(model_path, profile, source_dtypes)
            continue
        selected_head = admitted_head and is_head
        if selected_head:
            name = profile.lm_head_name()
            head_names.append(name)
        if (entry == "BF16" and source_dtypes is not None
                and name + ".weight" not in source_dtypes and name not in source_dtypes):
            raise TesseraExportLaneError(
                f"{name}: explicitly assigned BF16 source unit does not exist")
        if (name_projection.checkpoint_to_live(name + ".weight").outcome
                == DECLARED_OUT_OF_GRAPH and
                not selected_vision and not selected_head and
                (mtp_scope is None or mtp_scope.live_name(name + '.weight') is None)):
            if entry != "BF16":
                raise TesseraExportLaneError(
                    f"{name}: the model profile declares this unit outside the text "
                    f"graph, and the allocation chose {entry!r} for it; "
                    "this export requires source precision for the unit")
            outside_graph.append(name)
            continue
        if (entry != "BF16" and not name.startswith(body_root)
                and not selected_vision and not selected_head
                and (mtp_scope is None or mtp_scope.live_name(name + '.weight') is None)):
            raise TesseraExportLaneError(
                f"{name}: low-bit source unit is not owned by the profile's decoder "
                "body or selected MTP source scope; source existence does not "
                "establish a supported serving cell")
        projected[name] = entry
    visual_source_precision = {}
    if outside_graph and model_path is not None and profile.visual_root_prefixes():
        roster = profile.visual_linear_roster(model_path)
        visual_source_precision = {
            name: {"shape": roster[name]["shape"], "visual_root": roster[name]["visual_root"]}
            for name in outside_graph if name in roster
        }
    projected["__prismaquant__"] = {
        **metadata,
        "tessera_export_assignment": {
            "schema": "prismaquant.tessera_export_assignment.v1",
            "source_layer_config": str(source_path),
            "source_sha256": expected_sha256,
            "member_owners": dict(sorted(owners.items())),
            "source_precision_outside_graph": outside_graph,
            **({"output_head_names": head_names} if head_names else {}),
            **({"visual_source_precision": visual_source_precision} if visual_source_precision else {}),
        },
    }
    output = source_path.with_name(source_path.stem + ".tessera-source-units.json")
    payload = indent2_json_file_bytes(projected)
    atomic_write_bytes(output, payload)
    return {"plan_assignment": str(output),
            "plan_assignment_sha256": bytes_sha256hex(payload)}


# ---------------------------------------------------------------------------
# The driver's entry point
# ---------------------------------------------------------------------------
def cached_unit_encoder_source_proof_mode() -> str:
    """Translate this producer's dev switch into the reader's explicit input."""
    from .dev_mode import dev_mode_enabled

    return 'permissive' if dev_mode_enabled() else 'strict'


def read_cached_unit_bundle(manifest, directory, expected_units, source):
    """Read with the producer's mode, retaining and surfacing every warning."""
    import sys
    from tessera.cached_unit import CachedUnitBundle
    from .tessera_reuse_authority import PRODUCER_AUTHORITY

    bundle = CachedUnitBundle(
        manifest, directory, expected_units, source,
        encoder_source_proof_mode=cached_unit_encoder_source_proof_mode(),
        authority=PRODUCER_AUTHORITY)
    for warning in bundle.warnings:
        print('[cached-unit warning] ' + DIRECT_ASCII_SPACED_LAX.text(warning),
              file=sys.stderr)
    return bundle


def require_composed_cached_units(path: str | Path, *, scope: Mapping,
                                  metadata: Mapping) -> dict:
    """Bind an original-cohort bundle to this selection before export intake.

    Tessera owns child-document/package and complete-plan verification. This
    preflight additionally compares every selected MTP and carried body expert
    receipt to the bytes the allocation priced; the exporter hashes the blobs
    and derives their source/H/recipe identities at intake.
    """
    from tessera.cached_unit import COMPOSED_CACHE_SCHEMA, read_manifest

    path = Path(path)
    if not path.is_absolute() or path.is_symlink() or path.resolve() != path:
        raise TesseraExportLaneError('composed cached units need a canonical absolute manifest')
    raw = path.read_bytes()
    manifest = read_manifest(path)
    if not isinstance(manifest, Mapping) or manifest.get('schema') != COMPOSED_CACHE_SCHEMA:
        raise TesseraExportLaneError('selected MTP wires require a composed cached-unit bundle')
    body = scope.get('expert_projection')
    mtp = scope.get('mtp_expert_projection')
    if not isinstance(body, Mapping) or not isinstance(mtp, Mapping):
        raise TesseraExportLaneError('composed cached units need both priced producer projections')
    if body.get('source') != mtp.get('source'):
        raise TesseraExportLaneError('body and MTP producer checkpoint sources differ')
    expected = set(scope['by_unit'])
    bundle = read_cached_unit_bundle(manifest, path.parent, expected, body['source'])
    selection = metadata.get('mtp_selection', {})
    priced_mtp = selection.get('mtp_expert_wires') if isinstance(selection, Mapping) else None
    priced_body = body.get('units')
    if not isinstance(priced_mtp, Mapping) or not priced_mtp or not isinstance(priced_body, Mapping):
        raise TesseraExportLaneError('composed cache has no selected priced receipts')
    if set(priced_mtp) & set(priced_body):
        raise TesseraExportLaneError('body and MTP priced receipt rosters overlap')
    for cohort, records in (('body', priced_body), ('MTP', priced_mtp)):
        for name, record in records.items():
            if bundle.units.get(name) != record:
                raise TesseraExportLaneError(
                    f'{name}: composed cached {cohort} receipt differs from selected price')
    return {'path': str(path), 'sha256': bytes_sha256hex(raw),
            'units': len(bundle.units), 'children': bundle.child_manifests,
            'encoder_source_proof_mode': bundle.encoder_source_proof_mode,
            'warnings': bundle.warnings}


def preflight(model_path: str | Path, *, target=None,
              assignment_path: str | Path | None = None,
              hessian_path: str | Path | None = None,
              input_scales_path: str | Path | None = None,
              cached_expert_units: bool = False,
              cached_units_path: str | Path | None = None,
              target_profile: str | None = None,
              research_route_override: str | None = None) -> dict:
    """Every gate, in the order that puts the cheapest refusal first.

    ``research_route_override`` (#1275) is the operator's stated reason for
    admitting a research route: units whose route is not backed and
    device_qualified pass the scope gate, and the override, its reason, the
    profile and the units it admitted are stamped on the build anchor beside
    the route histogram (which the override REQUIRES).  It is accepted only
    for an ``emulation_only`` serving profile named by ``target_profile``; a
    shipping profile's gate stays strict.

    ``cached_expert_units`` additionally writes the producer's cached-unit
    bundle for the priced expert wires this allocation selected, into the
    campaign's own wire directory, and names it in the build anchor so the
    driver hands the exporter the path rather than reconstructing it.  An
    allocation that selects no routed expert unit bundles nothing -- including
    one that CARRIES the producer's projection and keeps every routed expert
    in BF16, which is a decision the allocator emits and this gate refused
    until #229.
    """
    from .layer_config import layer_config_metadata, prefill_frontier_replay_claim
    from .tessera_serving_scope import recipe_serving_metadata

    if research_route_override is not None:
        if not str(research_route_override).strip():
            raise TesseraExportLaneError(
                "--research-route-override needs a non-empty reason: the override "
                "is stamped on the shipcard and must say why the route is admitted")
        if assignment_path is None:
            raise TesseraExportLaneError(
                "--research-route-override admits the routes an ALLOCATION selected; "
                "pass --assignment")
        if target_profile is None:
            raise TesseraExportLaneError(
                "--research-route-override requires --target-profile naming an "
                "emulation_only research profile")
        from .serving_profiles import load_serving_profile

        if not load_serving_profile(target_profile).emulation_only:
            raise TesseraExportLaneError(
                f"--research-route-override is refused for profile {target_profile!r}: "
                "it is not emulation_only, so its route gate admits nothing "
                "unqualified (principle 9)")
    if assignment_path is not None:
        try:
            allocation = json.loads(Path(assignment_path).read_bytes())
            serving = recipe_serving_metadata(allocation, where=str(assignment_path))
            allocation_meta = layer_config_metadata(allocation) | serving
            prefill_frontier_replay_claim(allocation_meta)
        except ValueError as exc:
            raise TesseraExportLaneError(str(exc)) from exc
        if 'sampled_joint_proposal' in allocation_meta:
            raise TesseraExportLaneError(
                'sampled joint research assignment is pending independent '
                'validation; ordinary native export preflight remains closed')
        mtp = allocation_meta.get('mtp_selection')
        mtp_selected = (mtp.get('mtp_expert_wires') if isinstance(mtp, Mapping) else None)
        if mtp_selected and cached_units_path is None:
            raise TesseraExportLaneError(
                'selected MTP priced wires require --cached-units; no encode fallback')
        if cached_units_path is not None and not mtp_selected:
            raise TesseraExportLaneError('--cached-units was supplied without selected MTP receipts')
    elif cached_units_path is not None:
        raise TesseraExportLaneError('--cached-units requires an allocation')
    structure = require_declared_structure(model_path)
    target = require_serving_target(target)
    executes = require_executes_derived_from_contract()
    producer_tools = require_producer_tools()
    producer_repos = require_producer_repo_is_pinned()
    require_release_pin()
    scope = None
    build = None
    priced_inputs = None
    if assignment_path is not None:
        from .shipcard import (
            file_sha256, research_route_override_claim, route_histogram_claim)

        assignment_sha = file_sha256(assignment_path)
        if assignment_sha is None:
            raise TesseraExportLaneError(f"cannot hash allocation {assignment_path}")
        priced_inputs = require_priced_export_inputs(
            assignment_path, hessian_path=hessian_path,
            input_scales_path=input_scales_path)
        scope = require_assignment_scope(
            model_path, assignment_path, target=target,
            admit_research_routes=research_route_override is not None)
        composed_cache = (require_composed_cached_units(
            cached_units_path, scope=scope, metadata=allocation_meta)
            if cached_units_path is not None else None)
        build = {
            "source_model": str(model_path), "layer_config": str(Path(assignment_path).resolve()),
            "layer_config_sha": assignment_sha,
            "cached_encoder_source_proof_mode": cached_unit_encoder_source_proof_mode(),
            **prefill_frontier_replay_claim(allocation_meta),
            "priced_inputs": {
                "schema": ('tessera.priced_export_inputs.v2'
                           if priced_inputs.get('hessian_reference_binding') is not None
                           else 'tessera.priced_export_inputs.v1'),
                "hessian_capture_sha256": priced_inputs["hessian_capture_sha256"],
                "input_global_scales": priced_inputs["input_global_scales"],
                **({'hessian_reference_binding':priced_inputs['hessian_reference_binding']}
                   if priced_inputs.get('hessian_reference_binding') is not None else {}),
            },
        }
        # Principle 12: the recipe's route-status and activation-contract
        # counts travel on the card beside its bpp, and `lane_shipcard open
        # --build-json` stamps this anchor whole onto the card (#1377).
        route_histogram = route_histogram_claim(
            allocation_meta.get("serving_lane_provenance"))
        if route_histogram is not None:
            build["route_histogram"] = route_histogram
        if research_route_override is not None:
            if route_histogram is None:
                raise TesseraExportLaneError(
                    "--research-route-override requires the allocation's route "
                    "histogram (serving_lane_provenance): an admitted research "
                    "route is reported on the card beside its bpp (principle 12)")
            build["research_route_override"] = research_route_override_claim(
                profile=target_profile, reason=str(research_route_override).strip(),
                target_platform=(target.platform if target is not None else None),
                admitted_units=(scope or {}).get("research_route_admitted", {}))
        if priced_inputs.get("input_global_scale_policy") is not None:
            # The formula the artifact's own activation scalars came out of.
            # BESIDE priced_inputs for the same reason the grouping block is:
            # Tessera's exporter reads that block as a closed key set.  Until
            # #624 the policy travelled only in the campaign's cache directory,
            # so a reader holding the checkpoint had to chase an absolute path
            # on a shared mount to learn which of two 448x-apart headroom
            # conventions priced and serves it.
            build["tessera_activation_input_global_scale_policy"] = (
                priced_inputs["input_global_scale_policy"])
        if priced_inputs.get("activation_scale_grouping") is not None:
            # BESIDE priced_inputs, never inside it: Tessera's exporter reads
            # that block as a closed key set and refuses any other key.  The
            # build anchor is what `lane_shipcard open --build-json` stamps onto
            # the ship record, so a per-expert routed A-side reaches the card
            # as not qualified instead of dying in a transient report (#624).
            from .nvfp4_activation_contract import (
                ROUTED_EXECUTED_SCALE_GROUPING_SCHEMA,
            )
            build["tessera_activation_scale_grouping"] = {
                "schema": ROUTED_EXECUTED_SCALE_GROUPING_SCHEMA,
                "grouping": priced_inputs["activation_scale_grouping"],
                "qualified": priced_inputs["activation_scale_grouping_qualified"],
                "routed_units": priced_inputs[
                    "activation_scale_grouping_routed_units"],
            }
        if priced_inputs.get("served_activation_policy") is not None:
            build["served_activation_policy"] = priced_inputs["served_activation_policy"]
            build["activation_scale_pricing_input_equality_verified"] = True
        if scope is not None:
            from .digests import canonical_json_sha256_normalized

            serving_scope = allocation_meta["tessera_serving_scope"]
            build["tessera_serving_scope_sha256"] = canonical_json_sha256_normalized(
                serving_scope, where="Tessera serving scope")
            build["tessera_serving_target"] = serving_scope["target"]
            if composed_cache is not None:
                build['cached_units'] = composed_cache['path']
                build['cached_units_sha256'] = composed_cache['sha256']
                build['cached_units_selected'] = {
                    'units': composed_cache['units'],
                    'children': composed_cache['children'],
                    'encoder_source_proof_mode': composed_cache['encoder_source_proof_mode'],
                    'warnings': composed_cache['warnings']}
            # Copied from the scope receipt, never recomputed: the anchor is
            # the only machine-readable thing this CLI writes, and
            # `lane_shipcard open --build-json` stamps it whole onto the
            # artifact's ship record, so this is where a consumer of the
            # shipped bytes reads which path produced its routed experts
            # (#222).  Absence means a pre-#222 preflight, not priced wires.
            build[BUILD_ROUTED_EXPERT_BYTES_KEY] = scope[ROUTED_EXPERT_BYTES_KEY]
            projection = scope.get("expert_projection")
            if projection is not None:
                build["tessera_expert_stack_formats"] = dict(projection["stacks"])
                # Bundle exactly when priced wires are what produce the routed
                # bytes -- not merely when a projection is carried (#229).  An
                # allocation that keeps every routed expert in BF16 and selects
                # Tessera only for a dense Linear is one the allocator is
                # designed to emit: `allocation_expert_projection_block` keeps
                # the population and the projection and records the stack as
                # BF16, so the projection here is non-null with no selected
                # unit under it.  Testing non-null-ness handed that empty map
                # to the bundle writer, which refuses "no priced expert wires
                # to bundle" -- exit 2, no build anchor, on the normal driver
                # path, which always passes the flag.  The receipt's own value
                # is the predicate, so the anchor names a bundle in exactly the
                # runs whose bytes come from one, and `cached_units_manifest`
                # keeps refusing an empty bundle where one IS required.
                if cached_expert_units and composed_cache is None and (
                        scope[ROUTED_EXPERT_BYTES_KEY]
                        == ROUTED_EXPERT_BYTES_PRICED_WIRES):
                    build["cached_expert_units"] = str(
                        write_cached_expert_units(projection))
        if scope is not None:
            from .model_profiles import detect_profile
            build.update(_write_plan_assignment(
                assignment_path, expected_sha256=assignment_sha,
                profile=detect_profile(str(model_path)), model_path=model_path, admitted_head=True))
        if file_sha256(assignment_path) != assignment_sha:
            raise TesseraExportLaneError(
                "allocation changed during scoped preflight; no build anchor was produced")
    from .tessera_serving_runtime_pin import (
        load_tessera_serving_runtime_pin,
    )

    pin = load_tessera_serving_runtime_pin()
    from .lane_declarations import load_lane_spec
    from .shipcard import lane_gate_slots

    spec = load_lane_spec("tessera")
    report = {
        "structure": structure,
        "executes": list(executes),
        "producer_tools": list(producer_tools),
        "producer_repos": list(producer_repos),
        "unsupported_producer_tools": unsupported_producer_tool_lines(spec),
        "shipcard_slots": list(lane_gate_slots("tessera")),
        "unrecorded_gates": [
            {"gate": g.id, "reason": g.unrecorded_reason}
            for g in spec.unrecorded_gates()
        ],
        "pinned_version": pin.version,
        "pinned_commit": pin.commit,
        "quant_method": (priced_inputs or {}).get("quant_method", spec.quant_method),
    }
    if target is not None:
        report["serving_target"] = target.as_dict()
    if scope is not None:
        report["selected_serving_scope"] = scope
    if priced_inputs is not None:
        report["priced_inputs"] = priced_inputs
    if build is not None:
        report["build"] = build
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m prismaquant.tessera_export_lane",
        description=(
            "Preflight the EXPORT_CONTAINER=tessera arm: release pin, "
            "principle-14 executes derivation, declared structure."),
    )
    parser.add_argument("--model", required=True,
                        help="the source checkpoint run-pipeline.sh is building")
    parser.add_argument("--assignment", default=None,
                        help="selected layer_config.json to attest before plan translation")
    parser.add_argument("--hessian", default=None,
                        help="the Hessian capture the exporter will be handed "
                             "(the campaign's hessian_capture.pt); required "
                             "and identity-checked when the allocation was "
                             "priced H-aware, refused when it was not")
    parser.add_argument("--input-scales", default=None,
                        help="safetensors of <unit>.input_global_scale (the "
                             "campaign's input_scales.safetensors); required "
                             "to cover every selected unit whose route "
                             "executes a static activation contract")
    parser.add_argument("--target-profile", default=None,
                        help="serving profile supplying or cross-checking the exact platform")
    parser.add_argument("--research-route-override", default=None, metavar="REASON",
                        help="explicit per-run admission of a research route (#1275): "
                             "units whose route is not backed and device_qualified "
                             "pass the scope gate, and the override, REASON and the "
                             "admitted units are stamped on the build anchor beside "
                             "the route histogram. Refused unless --target-profile "
                             "names an emulation_only profile")
    parser.add_argument("--write-build-json", default=None,
                        help="write validated allocation facts for lane_shipcard open --build-json")
    parser.add_argument("--print-build-sha256", action="store_true",
                        help="print only the SHA-256 of the build bytes written; "
                             "send diagnostics to stderr for the exporter handoff")
    parser.add_argument("--write-cached-expert-units", action="store_true",
                        help="bundle the priced expert wires this allocation "
                             "selected into the campaign's wire directory "
                             "(tessera.cached_units.v1) and name the manifest "
                             "in the build anchor, for the exporter's "
                             "--cached-expert-units intake")
    parser.add_argument("--cached-units", default=None,
                        help="prebuilt composed cached-unit manifest for all selected "
                             "body and MTP Tessera units; required for MTP priced-wire reuse")
    from .tessera_serving_scope import add_serving_scope_arguments, serving_target_from_args

    add_serving_scope_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if args.print_build_sha256 and args.write_build_json is None:
            raise TesseraExportLaneError("--print-build-sha256 requires --write-build-json")
        if args.write_build_json is not None and args.assignment is None:
            raise TesseraExportLaneError("--write-build-json requires --assignment")
        if args.write_cached_expert_units and args.assignment is None:
            raise TesseraExportLaneError(
                "--write-cached-expert-units bundles the wires an ALLOCATION "
                "selected; pass --assignment")
        platform = None
        if args.target_profile is not None:
            from .serving_profiles import load_serving_profile

            platform = load_serving_profile(args.target_profile).target_platform
        target = serving_target_from_args(args, target_platform=platform)
        priced = {"hessian_path": args.hessian,
                  "input_scales_path": args.input_scales}
        if target is None and args.assignment is None:
            if args.hessian is not None or args.input_scales is not None:
                raise TesseraExportLaneError(
                    "--hessian/--input-scales bind priced inputs to an "
                    "allocation; pass --assignment")
            report = preflight(args.model)
        else:
            report = preflight(args.model, target=target,
                               assignment_path=args.assignment,
                               cached_expert_units=args.write_cached_expert_units,
                               cached_units_path=args.cached_units,
                               target_profile=args.target_profile,
                               research_route_override=args.research_route_override,
                               **priced)
        if args.write_build_json is not None:
            destination = Path(args.write_build_json)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".tmp")
            build_bytes = (DIRECT_ASCII_INDENT2_LAX.text(report["build"]) + "\n").encode("utf-8")
            temporary.write_bytes(build_bytes)
            temporary.replace(destination)
    except (TesseraExportLaneError, OSError, ValueError) as exc:
        print(f"[preflight] ERROR: EXPORT_CONTAINER=tessera: {exc}",
              file=sys.stderr)
        return 2
    # The hash is derived from the exact owned bytes, never a reopen of the
    # mutable destination. The driver retains it in argv across the handoff.
    output = sys.stderr if args.print_build_sha256 else sys.stdout
    if args.print_build_sha256:
        print(bytes_sha256hex(build_bytes))
    print("[preflight] tessera lane OK: "
          f"structure={report['structure']} "
          f"executes={report['executes']} "
          f"pin={report['pinned_version']}@{report['pinned_commit'][:12]}", file=output)
    print("[preflight] ship record this artifact must close: "
          + ", ".join(report["shipcard_slots"]), file=output)
    if "serving_target" in report:
        print("[preflight] explicit serving target: " + DIRECT_ASCII_SPACED_LAX.text(report["serving_target"]), file=output)
    if "selected_serving_scope" in report:
        print("[preflight] scoped selected units: "
              + str(len(report["selected_serving_scope"]["by_unit"])), file=output)
    if "cached_expert_units" in report.get("build", {}):
        print("[preflight] priced expert wires handed to the exporter: "
              + report["build"]["cached_expert_units"], file=output)
    for gate in report["unrecorded_gates"]:
        print(f"[preflight] gate {gate['gate']} is ADVISORY BY DECLARATION "
              f"(closes no shipcard slot): {gate['reason']}", file=output)
    for tool in report["unsupported_producer_tools"]:
        print(f"[preflight] producer-tool debt: {tool} has no stability "
              "promise", file=output)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
