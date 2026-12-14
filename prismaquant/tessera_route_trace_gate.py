"""Principle 14's serve-side leg on the Tessera lane (RobTand/prismaquant#575).

The producer leg holds already: every lane spec's ``executes`` map is derived
from the pinned runtime's packaged contract and refused on drift
(``tessera_export_lane.require_platform_executes_derived_from_contract``).
This module is the other leg. It compares the activation contracts an artifact
was PRICED on with the contracts a live serve actually DISPATCHED, and refuses
when they differ.

The served side is Tessera's own telemetry: a serve started with
``TESSERA_ROUTE_TRACE=<path>`` writes one ``tessera.route_trace/1`` JSON file
per process, so one per rank. Each entry is one counter keyed by
``(policy, shape, symbol, decoder, contract, kind)`` and carries ``launches``
and ``modules``, where ``modules`` is the number of distinct module prefixes
that dispatched under that key.

Qualification
=============

One observation grade qualifies, and the verdict says two separate things:
``granularity`` is what the trace IS, and ``exact_module_qualified`` is true
only when the whole gate passed. **Only the exact grade can agree.**

**Exact** (Tessera #509). The header stamps ``identity_version: 1``, ``rank``,
``world_size``, ``rank_source == "torch.distributed"``, a ``rank_conflict``
field and the platform the process latched; every entry carries
``module_names`` (the sorted real module prefixes it counted),
``unnamed_modules`` and ``dispatches_without_prefix``. The gate then compares
the price with the serve **per module**: every target ``config.json`` prices
must appear, under exactly the contract it was priced on, on every rank. Two
modules that swapped contracts are refused even though their histogram is
unchanged, and one module counted under two keys in one forward is refused.

Missing or unknown identity is NOT VERIFIED -- never a pass, and never a
quiet downgrade to the counts. That covers a legacy file that names no
modules, an absent ``identity_version``, a version this consumer does not read
(1 is read exactly; a future one is not "at least v1"), entries that name some
modules and not others, a null ``rank``/``world_size`` (a process that never
joined a group), a ``rank_source`` that is absent or is not
``torch.distributed``, an absent ``rank_conflict`` field, a ``""`` platform
(the producer's "never latched a token"), and ``unnamed_modules`` above zero.
A count is not a name, so none of these can be carried by the histogram
instead.

Conflicting identity is REFUSED: a non-null ``rank_conflict`` (the producer
records a later disagreeing rank observation rather than adopting it), a
stamped platform other than the one the price was derived for, a rank/world
pair that contradicts the traces supplied or the ``rankN`` label, a
``modules`` count that disagrees with ``len(module_names) + unnamed_modules``,
a repeated name in one entry, and any per-module disagreement with the price.

**Histogram.** A legacy trace names no modules. ``modules`` is then a count of
a set whose members the file does not emit, so the most it supports, exactly,
is a **module count per (route family, kind, activation contract), per token
count M, per rank**:

* ``shape`` is ``M{tokens}:N{rows}:K{cols}``. Within one M, entries with
  different N:K are different modules, and a dense forward (and a routed-MoE
  layer's one module) sees every token of that forward, so summing ``modules``
  over the entries of one M counts each served module once.
* Every M the trace recorded must give the same histogram. A module missing
  at one M, or counted twice at one M because it dispatched under two symbol
  or decoder keys, makes the histograms differ and the gate refuses. That is
  strict on purpose: relaxing it needs a measured serve, not an argument.
* Tensor parallelism shards a module across ranks and never splits it, so
  every rank must report the same histogram. Pipeline parallelism places
  different modules on different ranks and is refused by the same rule; the
  lane admits neither today.

The priced side is the artifact's own ``config.json``: each
``quantization_config.config_groups[*]`` target is one module, with a route
``scheme.family``, a ``structure`` (``dense`` or ``routed_moe``) and a
``grid``. The payload family is the pinned contract's ``formats[]`` row whose
``grid`` equals the scheme's, and the priced activation contract is what the
contract's ``lane_eligibility.platforms[<platform>].executes`` says that
payload family executes on the artifact's declared platform. Nothing here is
a local table.

The targets are CHECKPOINT names; the trace records each layer's ``prefix``,
the name vLLM built the module under. Before the exact comparison every
target is mapped into that namespace by the artifact's model profile
(``ModelProfile.served_module_name``, resolved from the same ``config.json``;
PQ #1490). GLM-5.3 serves its body under ``language_model.model.…`` and its
MTP draft layers under ``model.layers.N.…``, so a draft module traced under
the body's namespace is a module the price does not name. A profile that
declares no map compares the checkpoint names verbatim, and its verdict is
unchanged. A map is a name, never a count: an unnamed module stays NOT
VERIFIED whatever the map says.

The grade is one fact about the serve, not one per rank. If some ranks name
their modules and others do not, the result is NOT_VERIFIED before any
cross-rank histogram comparison. When every rank names its modules, comparison
is per module, so the exact grade is stronger than a histogram comparison.

What this does not see
======================

* Which module rode which contract. Two modules that swapped contracts leave
  the histogram unchanged. Tessera #509 closes this where the serve names its
  modules; a legacy trace is a histogram diagnosis and is NOT VERIFIED, never
  per-module qualified (``exact_module_qualified`` stays false).
* The activation REPRESENTATION. ``contract`` is a name, not the quantizer
  rule the kernel applied, so a right name over a wrong representation passes
  (RobTand/prismaquant#567 is that shape).
* Symbol and decoder correctness. They are recorded in the verdict; judging
  them per cell is the scoped ``route.census`` replay's job.
* Compiled forwards. The trace declines to count while torch.compile traces
  (a ``M*`` shape), so a compiled serve yields ``not_verified``, never a pass.
* Fallback and error dispatches. Only served dispatches are counted, so a
  module that fell back is ABSENT from the trace; the count comparison is
  what makes that absence a refusal.

The serving code (#1561)
========================

Since Tessera contract v41 the header also stamps ``serving_source_sha256``:
the ``tessera.package_source.v1`` digest of the Tessera tree the serve
started on. It is the check of the serving image's code against the code the
pin names, and an editable install cannot evade it. Under a v3 pin every
rank must stamp exactly the pinned digest: a different digest is REFUSED
naming both, an absent or null one is NOT VERIFIED, and a malformed one is
REFUSED. The verdict then carries ``serving_source_sha256`` with the pinned
and the served digests. Under a v2 pin the pin names no code, the key is
never read, and the verdict is exactly what it was before v41. The header
field is read separately from the engine reply, so a v2 verdict's header
block does not change for a trace that carries it. The check
rides this gate, so it is eager-only like the rest of it.

Three outcomes, never two. ``agree`` needs the exact grade AND every module
match. ``refused`` is a conflict: the observation disagrees with the price,
with its own header, or with itself. ``not_verified`` is no qualifying
observation: a rank's trace is missing, unreadable, empty, of another schema,
compiled, legacy-only, or missing any part of the identity. Only ``agree``
closes the shipcard slot; both other outcomes leave it unfilled, and
``shipcard`` reads the status rather than a flag.

Stdlib only, no torch and no ``tessera`` import at module scope: the
shipcard replays this at publication.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from typing import Any, Mapping, Never, Sequence

from . import frontier_trace_rs
from .digests import is_sha256hex

ROUTE_TRACE_SCHEMA = "tessera.route_trace/1"
VERDICT_SCHEMA = "prismaquant.tessera_route_trace_verdict/1"

AGREE = "agree"
REFUSED = "refused"
NOT_VERIFIED = "not_verified"

GRANULARITY = (
    "module count per (route family, kind, activation contract), "
    "per token count M, per rank; the trace names no modules"
)

#: The granularity a trace that names its modules supports (Tessera #509).
EXACT_GRANULARITY = (
    "module name per (route family, kind, activation contract), "
    "per token count M, per rank; the trace names its modules"
)

EXACT = "exact"

#: The only identity schema version this consumer reads (#509). A future
#: version is refused rather than read as v1: its fields are not these fields.
IDENTITY_VERSION = 1

#: The only ``rank_source`` that binds a trace to a rank. The producer reports
#: ``"unavailable"`` -- with a null rank -- for a process that never joined a
#: group, which is an unknown rank rather than rank 0.
RANK_SOURCE = "torch.distributed"

#: The trace's ``kind`` against the artifact's ``scheme.structure``.
TRACE_KIND_FOR_STRUCTURE = {"dense": "dense", "routed_moe": "moe"}

_LABEL_RANK = re.compile(r"^rank([0-9]+)(?::|$)")
#: The per-entry identity fields the #509 schema adds. All three travel
#: together: the names, the objects that have no stable name, and the
#: dispatches that arrived without one.
_IDENTITY_ENTRY_FIELDS = ("module_names", "unnamed_modules", "dispatches_without_prefix")
_COUNTER_FIELDS = ("policy", "shape", "symbol", "decoder", "contract", "kind")
_TRACE_SHAPE = re.compile(r"M(\*|[0-9]+):N([0-9]+):K([0-9]+)")


def _wire_int(value: Any, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value < 2**63


class TesseraRouteTraceError(ValueError):
    """The observation or the price disagrees, or an input is malformed."""


class RouteTraceNotVerified(TesseraRouteTraceError):
    """No usable observation exists. This is not a pass."""


def _key(family: str, kind: str, contract: str) -> str:
    return f"{family}/{kind}/{contract}"


def _decode(payload: Any, *, where: str, strict: bool = False) -> Mapping[str, Any]:
    """JSON-decode and schema-check one trace file."""
    if isinstance(payload, (bytes, str)):
        try:
            payload = frontier_trace_rs.decode_trace_json(payload) if strict else json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RouteTraceNotVerified(
                f"{where}: not readable JSON ({exc}); a partial or truncated "
                "trace is not an observation") from exc
        except (ValueError, RecursionError) as exc:
            raise TesseraRouteTraceError(f"{where}: malformed JSON ({exc})") from exc
    if not isinstance(payload, Mapping):
        raise TesseraRouteTraceError(f"{where}: trace is not a JSON object")
    if payload.get("schema") != ROUTE_TRACE_SCHEMA:
        raise RouteTraceNotVerified(
            f"{where}: schema {payload.get('schema')!r} is not "
            f"{ROUTE_TRACE_SCHEMA!r}")
    return payload


def _explain_decline(payload: Any, *, where: str) -> Never:
    """Classify an engine refusal. No diagnostic can supply a served observation."""
    doc = _decode(payload, where=where, strict=True)
    entries = doc.get("entries")
    if not isinstance(entries, list):
        raise TesseraRouteTraceError(f"{where}: entries must be a list")
    if doc.get("rank_conflict") is not None:
        raise TesseraRouteTraceError(f"{where}: the serve recorded a later disagreeing rank identity")

    version = doc.get("identity_version")
    rank, world = doc.get("rank"), doc.get("world_size")
    platform, source = doc.get("platform"), doc.get("rank_source")
    if version is not None and not _wire_int(version, -(2**63)):
        raise TesseraRouteTraceError(f"{where}: header identity_version must be an integer")
    if rank is not None and not _wire_int(rank):
        raise TesseraRouteTraceError(f"{where}: header rank must be a non-negative integer")
    if world is not None and not _wire_int(world, 1):
        raise TesseraRouteTraceError(f"{where}: header world_size must be a positive integer")
    if rank is not None and world is not None and rank >= world:
        raise TesseraRouteTraceError(f"{where}: header rank must be less than world_size")
    if platform is not None and not isinstance(platform, str):
        raise TesseraRouteTraceError(f"{where}: header platform must be a string")
    if source is not None and not isinstance(source, str):
        raise TesseraRouteTraceError(f"{where}: header rank_source must be a string")

    compiled = incomplete = no_prefix = False
    identity_fields = 0 if version is None else len(_IDENTITY_ENTRY_FIELDS)
    counters: set[tuple[str, ...]] = set()
    witnesses: dict[int, set[str]] = {}
    totals: Counter = Counter()
    max_digits = sys.get_int_max_str_digits()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise TesseraRouteTraceError(f"{where}: entry is not an object")
        for key in _COUNTER_FIELDS:
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise TesseraRouteTraceError(f"{where}: invalid {key}")
        counter = tuple(entry[key] for key in _COUNTER_FIELDS)
        policy, shape, _, _, _, kind = counter
        family, _, residency = policy.partition(":")
        if not family or not residency:
            raise TesseraRouteTraceError(f"{where}: invalid policy")
        if kind not in ("dense", "moe"):
            raise TesseraRouteTraceError(f"{where}: invalid kind")
        if counter in counters:
            raise TesseraRouteTraceError(f"{where}: duplicate counter key")
        counters.add(counter)
        match = _TRACE_SHAPE.fullmatch(shape)
        if not match or (max_digits and any(len(digits) > max_digits for digits in match.groups())):
            raise TesseraRouteTraceError(f"{where}: invalid shape")
        token_text = match[1]
        tokens = None if token_text == "*" else int(token_text)
        if tokens is not None and tokens >= 2**64:
            raise TesseraRouteTraceError(f"{where}: invalid token count")
        compiled |= tokens is None
        if not _wire_int(entry.get("launches"), 1):
            raise TesseraRouteTraceError(f"{where}: invalid launch count")
        modules = entry.get("modules")
        if not _wire_int(modules, 1):
            raise TesseraRouteTraceError(f"{where}: invalid module count")
        names, unnamed, prefixless = (entry.get(key) for key in _IDENTITY_ENTRY_FIELDS)
        if ((names is not None and (not isinstance(names, list)
                                     or any(not isinstance(name, str) or not name for name in names)))
                or (unnamed is not None and not _wire_int(unnamed))
                or (prefixless is not None and not _wire_int(prefixless))
                or (names is not None and unnamed is not None and len(names) + unnamed != modules)):
            raise TesseraRouteTraceError(f"{where}: invalid identity for modules={modules}")
        if names is not None and len(set(names)) != len(names):
            raise TesseraRouteTraceError(f"{where}: repeated module name in one entry")
        incomplete |= sum(value is not None for value in (names, unnamed, prefixless)) != identity_fields
        no_prefix |= bool(unnamed or prefixless)
        if tokens is None:
            continue
        totals[tokens] += modules
        if names is None:
            continue
        seen = witnesses.setdefault(tokens, set())
        for name in names:
            if name in seen:
                raise TesseraRouteTraceError(f"{where}: module {name!r} dispatched under multiple entries at M={tokens}")
            seen.add(name)

    if not entries:
        raise RouteTraceNotVerified(f"{where}: trace records no served dispatch")
    if compiled:
        raise RouteTraceNotVerified(f"{where}: compiled trace has no launch count")
    if incomplete or version not in (None, IDENTITY_VERSION):
        raise RouteTraceNotVerified(f"{where}: entries must name their modules under identity_version 1")
    if no_prefix:
        raise RouteTraceNotVerified(
            f"{where}: the serve reports modules with no stable prefix and a count is not a name")
    if version is not None:
        if rank is None or world is None or source != RANK_SOURCE:
            raise RouteTraceNotVerified(f"{where}: rank, world_size or rank_source is unknown")
        if "rank_conflict" not in doc:
            raise RouteTraceNotVerified(f"{where}: the header carries no rank_conflict field")
        if platform in (None, ""):
            raise RouteTraceNotVerified(f"{where}: process never latched a platform")
    if len(set(totals.values())) > 1:
        raise TesseraRouteTraceError(f"{where}: module count differs between token counts")
    if witnesses:
        first = min(witnesses)
        for m in sorted(witnesses):
            changed = witnesses[first] ^ witnesses[m]
            if changed:
                shown, rest = _sample(sorted(changed))
                items = [f"{name}: M={first} {'present' if name in witnesses[first] else None}, "
                         f"M={m} {'present' if name in witnesses[m] else None}" for name in shown]
                if rest:
                    items.append(rest)
                raise TesseraRouteTraceError(
                    f"{where}: the served modules differ between token counts: {', '.join(items)}")
    raise TesseraRouteTraceError(f"{where}: pq-frontier-trace-rs declined the trace")


def payload_family_for_grid(grid: str, formats: Mapping[str, Mapping[str, Any]], *, where: str) -> str:
    """The contract's one ``formats[]`` family whose grid is ``grid``."""
    matches = sorted(
        family for family, row in formats.items()
        if isinstance(row, Mapping) and row.get("grid") == grid)
    if len(matches) != 1:
        raise TesseraRouteTraceError(
            f"{where}: grid {grid!r} matches {matches or 'no'} formats[] "
            "families in the pinned contract; exactly one is required to "
            "derive its activation contract")
    return matches[0]


def priced_histogram(
    config: Mapping[str, Any],
    *,
    platform: str,
    executes_by_platform: Mapping[str, Mapping[str, "str | tuple[str, ...] | None"]],
    formats: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Count the artifact's Tessera modules per priced activation contract."""
    from .activation_operators import checkpoint_method, resolve_activation_contract

    quant = config.get("quantization_config") if isinstance(config, Mapping) else None
    if not isinstance(quant, Mapping):
        raise TesseraRouteTraceError("config.json needs quantization_config")
    groups = quant.get("config_groups")
    if not isinstance(groups, Mapping) or not groups:
        raise TesseraRouteTraceError(
            "config.json declares no Tessera config_groups; an artifact with "
            "nothing priced has nothing to compare")
    if platform not in executes_by_platform:
        raise TesseraRouteTraceError(
            f"the pinned contract publishes no platform {platform!r} "
            f"(published: {sorted(executes_by_platform)})")
    executes = executes_by_platform[platform]
    histogram: Counter = Counter()
    owners: dict[str, str] = {}
    operators = set()
    for name, group in sorted(groups.items()):
        where = f"config_groups.{name}"
        if not isinstance(group, Mapping):
            raise TesseraRouteTraceError(f"{where}: group is not an object")
        scheme = group.get("scheme")
        targets = group.get("targets")
        if not isinstance(scheme, Mapping):
            raise TesseraRouteTraceError(f"{where}: scheme is not an object")
        if not isinstance(targets, list) or not targets:
            raise TesseraRouteTraceError(f"{where}: targets must be a non-empty list")
        family = scheme.get("family")
        grid = scheme.get("grid")
        structure = scheme.get("structure", "dense")
        if not isinstance(family, str) or not family or not isinstance(grid, str) or not grid:
            raise TesseraRouteTraceError(f"{where}: scheme needs a family and a grid")
        if structure not in TRACE_KIND_FOR_STRUCTURE:
            raise TesseraRouteTraceError(f"{where}: unsupported structure {structure!r}")
        payload_family = payload_family_for_grid(grid, formats, where=where)
        try:
            declared = scheme.get("activation_contract")
            if "activation_contract" in scheme and not isinstance(declared, str):
                raise ValueError("activation_contract must be a string")
            operator = resolve_activation_contract(payload_family, declared)
        except (ValueError, KeyError) as exc:
            raise TesseraRouteTraceError(f"{where}: {exc}") from exc
        operators.add(operator)
        if payload_family not in executes:
            raise TesseraRouteTraceError(
                f"{where}: platform {platform!r} states nothing for "
                f"{payload_family}; an unstated family is not a backed one")
        published = executes[payload_family]
        backs = (operator in published if isinstance(published, tuple)
                 else operator == published == resolve_activation_contract(payload_family))
        if not backs:
            raise TesseraRouteTraceError(
                f"{where}: priced {payload_family} ({family}, grid {grid}) but "
                f"the pinned runtime has no native route for {operator!r} on {platform!r}")
        key = _key(family, TRACE_KIND_FOR_STRUCTURE[structure], operator)
        for owner in targets:
            if not isinstance(owner, str) or not owner or owner in owners:
                raise TesseraRouteTraceError(f"{where}: malformed or duplicate target {owner!r}")
            owners[owner] = key
            histogram[key] += 1
    if quant.get("quant_method") != checkpoint_method(operators):
        raise TesseraRouteTraceError("config.json quant_method differs from selected activation contracts")
    return {"histogram": dict(sorted(histogram.items())), "owners": dict(sorted(owners.items()))}


def _histogram_difference(priced: Mapping[str, int], served: Mapping[str, int]) -> list[str]:
    lines = []
    for key in sorted(set(priced) | set(served)):
        want, got = priced.get(key, 0), served.get(key, 0)
        if want != got:
            lines.append(f"{key}: priced {want} module(s), served {got}")
    return lines


def _sample(names: Sequence[str], *, limit: int = 8) -> tuple[list[str], str | None]:
    """``(shown, rest)``: at most ``limit`` real names, so one bad shard cannot
    fill a receipt, and the count of the others as text.

    ``rest`` is the gate's own words, not a module. It is returned apart from
    ``shown`` so no caller can look it up as a name: a receipt once read
    ``(257 further module(s)): served None but the price names no such module``
    and sent a campaign after a naming bug that did not exist (#1620).
    ``rest`` is ``None`` when every name is shown.
    """
    if len(names) <= limit:
        return list(names), None
    return list(names[:limit]), f"({len(names) - limit} further module(s) not shown)"


def served_namespace(
    config: Mapping[str, Any], owners: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str], str]:
    """The priced owners in the namespace the serve's trace names them in.

    Returns ``(priced modules, renamed, profile name)``. ``priced modules`` is
    ``{served module prefix: contract key}``, the price keyed the way the
    trace keys it. ``renamed`` holds ``{checkpoint target: served name}`` for
    every target whose name changed, and is empty for a profile that attests
    no runtime namespace.

    ``config_groups`` targets are checkpoint names; Tessera records each
    layer's ``prefix``, which is the name vLLM built the module under. The two
    differ wherever the model class declares an ``hf_to_vllm_mapper`` (PQ
    #1490). The map is the model profile's
    (``ModelProfile.served_module_name``), resolved from this ``config.json``,
    and nothing about it is restated here. A profile that declares no map
    keeps the checkpoint names, so the comparison is the verbatim one this
    gate always made.

    A map the profile cannot apply, and two targets that land on one served
    name, are refused: either would let one served module stand for a price
    it does not carry.
    """
    # Function scope: model_profiles imports torch, and this module stays
    # stdlib-only at import (the shipcard replays it at publication).
    from prismaquant.model_profiles.registry import profile_from_config

    try:
        profile = profile_from_config(config)
    except (RuntimeError, ValueError) as exc:
        raise TesseraRouteTraceError(
            f"no model profile resolves this config.json ({exc}); the priced "
            "targets cannot be named in the serve's namespace") from exc
    modules: dict[str, str] = {}
    renamed: dict[str, str] = {}
    source: dict[str, str] = {}
    for owner, key in sorted(owners.items()):
        try:
            name = profile.served_module_name(owner, config)
        except ValueError as exc:
            raise TesseraRouteTraceError(
                f"priced target {owner!r}: the {profile.name} profile cannot "
                f"name it in the serve's namespace: {exc}") from exc
        if not isinstance(name, str) or not name:
            raise TesseraRouteTraceError(
                f"priced target {owner!r}: the {profile.name} profile maps it "
                f"to {name!r}, not a module name")
        if name in modules:
            raise TesseraRouteTraceError(
                f"priced targets {source[name]!r} and {owner!r} both map to the "
                f"served module {name!r} under the {profile.name} profile; one "
                "served module cannot carry two prices")
        modules[name] = key
        source[name] = owner
        if name != owner:
            renamed[owner] = name
    return dict(sorted(modules.items())), dict(sorted(renamed.items())), profile.name


def _module_difference(
    priced: Mapping[str, str], served: Mapping[str, str],
    checkpoint: Mapping[str, str] | None = None,
) -> list[str]:
    """``priced`` and ``served`` are ``{module prefix: contract key}``.

    The whole point of the exact grade: a contract that moved from one module
    to another leaves the counts alone and shows up here. ``checkpoint`` is
    ``{served name: checkpoint target}`` for priced names the profile renamed,
    so a refusal names both spellings.
    """
    checkpoint = checkpoint or {}
    differing = [name for name in sorted(set(priced) | set(served))
                 if priced.get(name) != served.get(name)]
    lines = []
    shown, rest = _sample(differing)
    for name in shown:
        want, got = priced.get(name), served.get(name)
        label = (f"{name} (priced as {checkpoint[name]})"
                 if name in checkpoint else name)
        if want is None:
            lines.append(f"{label}: served {got} but the price names no such module")
        elif got is None:
            lines.append(f"{label}: priced {want}, served by no module")
        else:
            lines.append(f"{label}: priced {want} but served {got}")
    if rest is not None:
        lines.append(rest)
    return lines


#: The header key Tessera v41 stamps with the serving tree's digest.
SERVING_SOURCE_FIELD = "serving_source_sha256"

#: The default of :func:`compare_route_traces`' code check: the tracked pin.
_TRACKED_PIN = object()


def serving_source_refusal(
    traces: Sequence[tuple[str, Any]], pinned: str, *, where: str = "trace",
) -> tuple[str, str, dict[str, Any]] | None:
    """Compare every rank's header digest with the pinned one (#1561).

    Returns ``None`` when every rank stamps ``pinned``; otherwise ``(status,
    detail, served)``. A malformed or different digest on any rank is a
    conflict (REFUSED, both digests named); an absent or null one on any
    rank, with no conflict elsewhere, is NOT VERIFIED. ``served`` maps each
    rank label to what its header stamps (``None`` when absent).
    """
    served: dict[str, Any] = {}
    conflicts: list[str] = []
    absent: list[str] = []
    for label, payload in traces:
        document = _decode(payload, where=f"{where}[{label}]")
        value = document.get(SERVING_SOURCE_FIELD)
        served[label] = value
        if value is None:
            absent.append(label)
        elif not is_sha256hex(value):
            conflicts.append(
                f"rank {label} stamps a malformed {SERVING_SOURCE_FIELD} "
                f"{value!r} (not 64 lowercase hex digits)")
        elif value != pinned:
            conflicts.append(
                f"rank {label} served code {value}, and the pin names {pinned}")
    if conflicts:
        return REFUSED, (
            "REFUSED: the serve ran other Tessera code than the pin names: "
            + "; ".join(conflicts)
            + "; a route observed on other code attests nothing about the "
            "pinned code (#1561)"), served
    if absent:
        return NOT_VERIFIED, (
            f"NOT VERIFIED: rank(s) {absent} stamp no {SERVING_SOURCE_FIELD}, "
            f"so which Tessera code served is unknown; the pin names {pinned} "
            "and an absent digest is never a match (#1561)"), served
    return None


def compare_route_traces(
    traces: Sequence[tuple[str, Any]],
    *,
    expected_ranks: int,
    config: Mapping[str, Any],
    platform: str,
    executes_by_platform: Mapping[str, Mapping[str, "str | tuple[str, ...] | None"]],
    formats: Mapping[str, Mapping[str, Any]],
    serving_source_sha256: Any = _TRACKED_PIN,
) -> dict[str, Any]:
    """One serve's traces against the WHOLE price.

    This is the per-serve verdict. An artifact whose price names a module that
    a single serve never dispatches (an MTP draft layer under a non-speculative
    serve) can never pass it; :func:`compare_artifact_route_traces` is the
    artifact-level gate, and judges the union of the serve phases (#1626).
    """
    return _compare_route_traces(
        traces, expected_ranks=expected_ranks, config=config, platform=platform,
        executes_by_platform=executes_by_platform, formats=formats,
        serving_source_sha256=serving_source_sha256, stop_before_price=False)


#: ``status`` of a verdict that read every observation cleanly and stopped
#: before comparing it with the price (an artifact-level caller compares it).
_PENDING = "PENDING"


def _compare_route_traces(
    traces: Sequence[tuple[str, Any]],
    *,
    expected_ranks: int,
    config: Mapping[str, Any],
    platform: str,
    executes_by_platform: Mapping[str, Mapping[str, "str | tuple[str, ...] | None"]],
    formats: Mapping[str, Mapping[str, Any]],
    serving_source_sha256: Any = _TRACKED_PIN,
    stop_before_price: bool,
) -> dict[str, Any]:
    """The whole per-serve gate. Returns a verdict whose ``status`` is one of three.

    ``stop_before_price`` returns ``status == "PENDING"`` instead of comparing
    the served modules with the price, once every check that concerns the
    serve alone (files, ranks, code digest, identity, platform, rank
    agreement) has passed on an exact-grade trace; a histogram-grade trace is
    NOT VERIFIED there, since no per-module claim can be read from it.

    ``traces`` is ``[(rank_label, payload_or_None), ...]`` in rank order; a
    ``None`` payload is a rank whose trace file does not exist. The priced side
    is computed first, so a malformed or unbacked price raises
    :class:`TesseraRouteTraceError` whatever the traces say.

    ``serving_source_sha256`` is the pinned serving code digest (#1561). The
    default reads the tracked pin, so a caller that passes nothing is checked
    against it. ``None`` (a v2 pin) skips the check and adds nothing to the
    verdict.
    """
    if serving_source_sha256 is _TRACKED_PIN:
        from . import tessera_serving_runtime_pin

        pinned = tessera_serving_runtime_pin.pinned_serving_source_sha256()
    else:
        pinned = serving_source_sha256
    if pinned is not None and not is_sha256hex(pinned):
        raise TesseraRouteTraceError(
            f"the pinned serving_source_sha256 must be 64 lowercase hex digits, got {pinned!r}")
    if type(expected_ranks) is not int or expected_ranks < 1:
        raise TesseraRouteTraceError("expected_ranks must be a positive integer")
    priced = priced_histogram(
        config, platform=platform,
        executes_by_platform=executes_by_platform, formats=formats)
    priced_modules, renamed, profile_name = served_namespace(config, priced["owners"])
    verdict: dict[str, Any] = {
        "schema": VERDICT_SCHEMA,
        "granularity": GRANULARITY,
        "exact_module_qualified": False,
        "platform": platform,
        "expected_ranks": expected_ranks,
        "ranks": [label for label, _payload in traces],
        "priced": priced["histogram"],
        "priced_owners": priced["owners"],
        "served": None,
        "served_by_rank": {},
        "served_modules": None,
        "header": {},
    }
    if renamed:
        # Only when a name changed, so a profile that declares no map leaves
        # the verdict exactly as it was before the map existed.
        verdict["served_namespace"] = {"profile": profile_name, "renamed": renamed}
    checkpoint_of = {served: owner for owner, served in renamed.items()}

    def _finish(status: str, detail: str) -> dict[str, Any]:
        verdict["status"] = status
        verdict["detail"] = detail
        return verdict

    labels = [label for label, _payload in traces]
    if len(set(labels)) != len(labels):
        raise TesseraRouteTraceError(f"rank labels repeat: {labels}")
    if len(traces) != expected_ranks:
        return _finish(NOT_VERIFIED, (
            f"NOT VERIFIED: {len(traces)} rank trace(s) supplied for "
            f"{expected_ranks} expected rank(s); every rank's trace is required"))
    missing = [label for label, payload in traces if payload is None]
    if missing:
        return _finish(NOT_VERIFIED, (
            f"NOT VERIFIED: no route trace for rank(s) {missing}; a missing "
            "observation is not a pass"))
    served_by_rank: dict[str, Any] = {}
    headers: dict[str, Any] = {}
    grades: dict[str, str] = {}
    served_modules: dict[str, Any] = {}
    try:
        for label, payload in traces:
            where = f"trace[{label}]"
            try:
                headers[label], grades[label], served_by_rank[label], modules = frontier_trace_rs.route_trace(payload)
            except frontier_trace_rs.TraceDeclined as exc:
                if exc.__cause__ is not None:
                    raise TesseraRouteTraceError(f"{where}: {exc}") from exc
                _explain_decline(payload, where=where)
            if grades[label] == EXACT:
                served_modules[label] = modules
    except RouteTraceNotVerified as exc:
        return _finish(NOT_VERIFIED, f"NOT VERIFIED: {exc}")
    except TesseraRouteTraceError as exc:
        verdict["served_by_rank"] = served_by_rank
        return _finish(REFUSED, f"REFUSED: {exc}")
    verdict["header"] = headers
    verdict["served_by_rank"] = served_by_rank
    if pinned is not None:
        # Every trace has parsed, so a missing observation is already
        # reported; what is left is whether each rank ran the pinned code.
        code = serving_source_refusal(traces, pinned)
        verdict[SERVING_SOURCE_FIELD] = {
            "pinned": pinned,
            "served": (code[2] if code is not None else
                       {label: pinned for label in labels}),
        }
        if code is not None:
            return _finish(code[0], code[1])

    grade = set(grades.values())
    if len(grade) > 1:
        # A set in which some ranks carry an identity and others do not is
        # incomplete, not in conflict: no per-module claim can be read from it,
        # and the counts cannot be read in its place either.
        return _finish(NOT_VERIFIED, (
            "NOT VERIFIED: ranks do not carry the same identity: " + ", ".join(
                f"{label} {'names its modules' if grades[label] == EXACT else 'names no modules'}"
                for label in labels)
            + "; a per-module comparison needs every rank to name its modules, "
            "and the counts are not a substitute (#509)"))
    grade = grade.pop()
    verdict["granularity"] = EXACT_GRANULARITY if grade == EXACT else GRANULARITY
    if grade == EXACT:
        verdict["served_modules"] = served_modules

    # The serve's own rank/world binding (#509). Every part of it has already
    # been read per file; what is left is the set the ranks make together, and
    # a set that contradicts the claim is a conflict rather than a gap.
    if grade == EXACT:
        stamped_ranks = sorted(headers[label]["rank"] for label in labels)
        world_sizes = sorted({headers[label]["world_size"] for label in labels})
        if len(world_sizes) != 1:
            return _finish(REFUSED, (
                "REFUSED: rank traces disagree on world_size: "
                + repr(world_sizes)))
        world_size = world_sizes[0]
        if world_size != expected_ranks or world_size != len(traces):
            return _finish(REFUSED, (
                f"REFUSED: the traces stamp world_size={world_size} but "
                f"{len(traces)} trace(s) were supplied for {expected_ranks} "
                "expected rank(s); the observation and the claim are different "
                "serves"))
        if stamped_ranks != list(range(world_size)):
            return _finish(REFUSED, (
                f"REFUSED: the traces stamp ranks {stamped_ranks}, which is not "
                f"every rank of world_size={world_size}"))
        for label in labels:
            embedded = _LABEL_RANK.match(label)
            if embedded is None:
                continue
            if int(embedded.group(1)) != headers[label]["rank"]:
                return _finish(REFUSED, (
                    f"REFUSED: trace {label!r} is bound to rank "
                    f"{embedded.group(1)} but its own header stamps rank "
                    f"{headers[label]['rank']}"))
        platforms = sorted({headers[label]["platform"] for label in labels})
        if len(platforms) > 1:
            return _finish(REFUSED, (
                "REFUSED: rank traces disagree on platform: " + repr(platforms)))
        if platforms[0] != platform:
            return _finish(REFUSED, (
                f"REFUSED: the serve recorded platform {platforms[0]!r} but the "
                f"price is for {platform!r}; what a family executes is a "
                "per-platform fact"))

    first_label = labels[0]
    served = served_by_rank[first_label]["histogram"]
    verdict["served"] = served
    disagreeing = [label for label in labels[1:]
                   if served_by_rank[label]["histogram"] != served]
    if disagreeing:
        parts = [f"rank {first_label} {served}"] + [
            f"rank {label} {served_by_rank[label]['histogram']}" for label in disagreeing]
        return _finish(REFUSED, (
            "REFUSED: ranks served different module histograms; tensor "
            "parallelism shards a module and never splits it: " + "; ".join(parts)))
    if stop_before_price:
        if grade != EXACT:
            return _finish(NOT_VERIFIED, (
                "NOT VERIFIED: the trace is histogram grade, not per-module; "
                "the artifact gate compares module names, which it does not "
                "carry (#509)"))
        verdict["status"] = _PENDING
        verdict["detail"] = ""
        return verdict
    if grade == EXACT:
        for label in labels:
            difference = _module_difference(
                priced_modules, served_modules[label], checkpoint_of)
            if difference:
                return _finish(REFUSED, (
                    "REFUSED: the priced and served activation contracts differ "
                    "per module on platform " + repr(platform) + " (rank "
                    + label + "): " + "; ".join(difference)))
        # Only now: every named module on every rank matched its price, so the
        # per-module claim is what actually passed.
        verdict["exact_module_qualified"] = True
        total = len(priced["owners"])
        mapped = (f"; {len(renamed)} priced target(s) named in the serve's "
                  f"namespace by the {profile_name} profile" if renamed else "")
        return _finish(AGREE, (
            f"exact per-module: {total} named module(s) on every rank served "
            f"the activation contract they were priced on, across "
            f"{len(labels)} rank(s): "
            + ", ".join(f"{key}={count}" for key, count in served.items())
            + mapped))
    difference = _histogram_difference(priced["histogram"], served)
    if difference:
        return _finish(REFUSED, (
            "REFUSED: the priced and served activation-contract histograms "
            "differ on platform " + repr(platform) + ": " + "; ".join(difference)))
    total = sum(served.values())
    # The histogram agrees, and it still cannot qualify: the trace names no
    # modules, so nothing here says which module rode which contract.
    return _finish(NOT_VERIFIED, (
        f"NOT VERIFIED: the trace is histogram grade, not per-module: "
        f"{total} module(s) on every rank match the priced activation-contract "
        f"counts across {len(labels)} rank(s) ("
        + ", ".join(f"{key}={count}" for key, count in served.items())
        + "), but the file names no modules, so which module rode which "
        "contract is not something it can support (#509)"))


#: Schema of :func:`compare_artifact_route_traces`' verdict.
ARTIFACT_VERDICT_SCHEMA = "prismaquant.tessera_route_trace_artifact_verdict/1"


def compare_artifact_route_traces(
    phases: Mapping[str, Sequence[tuple[str, Any]]],
    *,
    expected_ranks: int,
    config: Mapping[str, Any],
    platform: str,
    executes_by_platform: Mapping[str, Mapping[str, "str | tuple[str, ...] | None"]],
    formats: Mapping[str, Mapping[str, Any]],
    serving_source_sha256: Any = _TRACKED_PIN,
) -> dict[str, Any]:
    """The ARTIFACT's route gate: its price against the union of its serve phases (#1626).

    ``phases`` is ``{phase name: [(rank_label, payload_or_None), ...]}``, the
    serves the caller CLAIMS observed this artifact. Nothing is inferred from
    which files exist: a claimed phase whose trace is missing, empty or short
    is NOT VERIFIED, and a phase nobody claims is not consulted. A module the
    price names but no claimed phase dispatches (an MTP draft layer whose
    only dispatcher is the speculative serve) is REFUSED; so is a module some
    phase serves that the price does not name, and a module served on a
    contract other than its priced one in ANY phase that dispatches it.

    Each phase is first read with every check that concerns that serve alone
    (:func:`compare_route_traces` minus the price comparison). The per-phase
    whole-price verdict is kept under ``phases`` and labelled ``diagnostic``:
    it is not the gate, and a phase that legitimately dispatches a subset of
    the price is REFUSED there. A REFUSED phase outranks a NOT VERIFIED one.
    """
    if not isinstance(phases, Mapping):
        raise TesseraRouteTraceError(
            "phases must be a mapping {phase name: [(rank label, trace), ...]}: "
            "the serves this artifact claims are stated, never inferred")
    common = dict(
        expected_ranks=expected_ranks, config=config, platform=platform,
        executes_by_platform=executes_by_platform, formats=formats,
        serving_source_sha256=serving_source_sha256)
    priced = priced_histogram(
        config, platform=platform,
        executes_by_platform=executes_by_platform, formats=formats)
    priced_modules, renamed, profile_name = served_namespace(config, priced["owners"])
    checkpoint_of = {served: owner for owner, served in renamed.items()}
    verdict: dict[str, Any] = {
        "schema": ARTIFACT_VERDICT_SCHEMA,
        "granularity": GRANULARITY,
        "exact_module_qualified": False,
        "platform": platform,
        "expected_ranks": expected_ranks,
        "phase_names": list(phases),
        "phases": {},
        "priced": priced["histogram"],
        "priced_owners": priced["owners"],
        "served_union": None,
        "served_by_phase": {},
        "not_served_in_every_phase": {},
    }
    if renamed:
        verdict["served_namespace"] = {"profile": profile_name, "renamed": renamed}

    def _finish(status: str, detail: str) -> dict[str, Any]:
        verdict["status"] = status
        verdict["detail"] = detail
        return verdict

    if not phases:
        return _finish(NOT_VERIFIED, (
            "NOT VERIFIED: no serve phase was claimed; the artifact gate "
            "judges the phases it is given and infers none"))

    refused: list[str] = []
    unverified: list[str] = []
    served_by_phase: dict[str, dict[str, str]] = {}
    for name, traces in phases.items():
        if isinstance(traces, (str, bytes)) or not isinstance(traces, Sequence):
            raise TesseraRouteTraceError(
                f"phase {name!r}: traces must be a list of (rank label, trace)")
        diagnostic = _compare_route_traces(traces, stop_before_price=False, **common)
        diagnostic["diagnostic"] = True
        verdict["phases"][name] = diagnostic
        observed = _compare_route_traces(traces, stop_before_price=True, **common)
        if observed["status"] == REFUSED:
            refused.append(f"phase {name!r}: {observed['detail']}")
            continue
        if observed["status"] == NOT_VERIFIED:
            unverified.append(f"phase {name!r}: {observed['detail']}")
            continue
        per_rank = observed["served_modules"]
        first, *rest = list(per_rank)
        modules = per_rank[first]
        odd = [label for label in rest if per_rank[label] != modules]
        if odd:
            refused.append(
                f"phase {name!r}: ranks {first} and {odd} served different modules; "
                "tensor parallelism shards a module and never splits it")
            continue
        if not modules:
            unverified.append(f"phase {name!r}: NOT VERIFIED: the trace records no dispatch")
            continue
        served_by_phase[name] = dict(modules)
    verdict["served_by_phase"] = served_by_phase
    if refused:
        return _finish(REFUSED, "REFUSED: " + "; ".join(refused))
    union: dict[str, str] = {}
    problems: list[str] = []
    for name, modules in served_by_phase.items():
        # Only the modules this phase dispatched: what it did not dispatch is
        # the union's business, not a defect of the phase.
        difference = _module_difference(
            {module: priced_modules[module] for module in modules if module in priced_modules},
            modules, checkpoint_of)
        problems.extend(f"phase {name!r}: {line}" for line in difference)
        union.update(modules)
    if unverified:
        # A refusal outranks a missing observation: a contract that already
        # disagrees in an observed phase does not wait for the missing one.
        # "Priced but served by no phase" is not judged here, because a phase
        # nobody could read may be the one that serves it.
        if problems:
            return _finish(REFUSED, (
                "REFUSED: the observed phases already disagree with the price on "
                "platform " + repr(platform) + ": " + "; ".join(problems)
                + "; unobserved: " + "; ".join(
                    u.replace("NOT VERIFIED: ", "", 1) for u in unverified)))
        return _finish(NOT_VERIFIED, "NOT VERIFIED: " + "; ".join(
            u.replace("NOT VERIFIED: ", "", 1) for u in unverified)
            + "; a claimed phase with no observation is not a pass")
    verdict["served_union"] = dict(sorted(union.items()))
    unserved = sorted(set(priced_modules) - set(union))
    shown, rest = _sample(unserved)
    for module in shown:
        label = (f"{module} (priced as {checkpoint_of[module]})"
                 if module in checkpoint_of else module)
        problems.append(
            f"{label}: priced {priced_modules[module]}, served by no phase "
            f"({', '.join(map(repr, served_by_phase))} claimed)")
    if rest is not None:
        problems.append(rest)
    verdict["not_served_in_every_phase"] = {
        module: sorted(n for n, modules in served_by_phase.items() if module not in modules)
        for module in sorted(union)
        if any(module not in modules for modules in served_by_phase.values())}
    if problems:
        return _finish(REFUSED, (
            "REFUSED: the priced activation contracts and the modules the "
            "claimed phases served differ on platform " + repr(platform)
            + ": " + "; ".join(problems)))
    verdict["granularity"] = EXACT_GRANULARITY
    verdict["exact_module_qualified"] = True
    late = verdict["not_served_in_every_phase"]
    late_shown, late_rest = _sample(list(late), limit=4)
    if late_rest is not None:
        late_shown.append(late_rest)
    return _finish(AGREE, (
        f"exact per-module: {len(priced_modules)} priced module(s), every one "
        f"served on its priced contract in each phase that dispatches it, across "
        f"{len(served_by_phase)} phase(s) ({', '.join(map(repr, served_by_phase))})"
        + (f"; {len(late)} module(s) not dispatched in every phase: "
           + ", ".join(late_shown) if late else "")))


def load_trace_contract() -> tuple[dict[str, dict[str, "str | tuple[str, ...] | None"]], dict[str, dict[str, Any]]]:
    """``(executes_by_platform, formats)`` from the pinned packaged contract.

    Read through the same dependency-free home the scoped census uses. An
    absent package or table raises: with no contract there is no priced
    contract to compare against, and that is not a pass.
    """
    from .tessera_route_receipt import _current_scoped_contract

    try:
        table, formats = _current_scoped_contract()
    except ModuleNotFoundError as exc:
        raise TesseraRouteTraceError(
            f"no packaged Tessera runtime contract is importable ({exc}); the "
            "priced activation contracts cannot be derived") from exc
    if not getattr(table, "present", False):
        raise TesseraRouteTraceError(
            "the packaged Tessera contract publishes no lane_eligibility "
            "table; the priced activation contracts cannot be derived")
    executes = {key: dict(entry.activation_contracts or entry.executes)
                for key, entry in sorted(table.platform_entries.items())}
    if not executes:
        raise TesseraRouteTraceError(
            "the packaged Tessera contract publishes no platform axis; what a "
            "platform executes cannot be derived")
    return executes, dict(formats)


def resolve_platform(build: Mapping[str, Any] | None, requested: str | None) -> str:
    """The platform to price on: the card's scoped target, or the caller's.

    Both, when present, must agree. Neither is a refusal: the trace carries no
    platform on a legacy file, and what a family executes is a per-platform
    fact. A #509 file does stamp its platform, and
    :func:`compare_route_traces` refuses one that differs from this answer.
    """
    target = (build or {}).get("tessera_serving_target")
    scoped = target.get("platform") if isinstance(target, Mapping) else None
    if requested and scoped and requested != scoped:
        raise TesseraRouteTraceError(
            f"requested platform {requested!r} differs from the card's scoped "
            f"target platform {scoped!r}")
    platform = requested or scoped
    if not isinstance(platform, str) or not platform:
        raise TesseraRouteTraceError(
            "no serving platform: the card carries no tessera_serving_target "
            "and none was given; the trace does not say where it ran")
    return platform
