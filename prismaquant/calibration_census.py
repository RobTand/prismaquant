"""Bind the calibration draw, capture groups and model roster."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import functools
import json
import math
from pathlib import Path
import re

from . import joint_quanta_rs
from .digests import text_sha256hex


CENSUS_SCHEMA = "prismaquant.calibration_census.v1"
CAPTURE_UNITS_SCHEMA = "prismaquant.capture_units.v1"


class CaptureSelectionError(ValueError):
    """A selection does not cover complete capture groups."""


def validate_capture_selection(selection, *, path="in-memory") -> dict:
    """A capture accepts only complete groups of unique units."""
    if not isinstance(selection, dict) or selection.get("schema") != CAPTURE_UNITS_SCHEMA:
        raise RuntimeError(f"--units {path}: not a {CAPTURE_UNITS_SCHEMA} selection")
    if set(selection) & {"sampled", "audit", "inclusion_probability", "inclusion_weights", "stack_samples", "partition"}:
        raise RuntimeError(f"--units {path}: a capture requires whole groups")
    groups = selection.get("groups")
    if not isinstance(groups, list) or not groups:
        raise RuntimeError(f"--units {path}: names no capture group")
    seen, keys = set(), set()
    for entry in groups:
        if (not isinstance(entry, dict) or set(entry) != {"key", "members"}
                or not isinstance(entry["key"], str) or not entry["key"]
                or not isinstance(entry["members"], list) or not entry["members"]
                or not all(isinstance(m, str) and m for m in entry["members"])):
            raise RuntimeError(f"--units {path}: a fresh capture records whole groups with only key and members")
        if entry["key"] in keys:
            raise RuntimeError(f"--units {path}: anchor group {entry['key']!r} selected twice")
        keys.add(entry["key"])
        members = set(entry["members"])
        if len(members) != len(entry["members"]) or seen.intersection(members):
            raise RuntimeError(f"--units {path}: duplicate capture members")
        seen.update(members)
    return selection


def load_capture_selection(path) -> dict:
    return validate_capture_selection(json.loads(Path(path).read_text()), path=path)


def draw_stack_sample(weights: "Mapping[str, float]", n: int, *,
                      seed: int, stack: str) -> dict:
    """A fixed-size PPS draw over one stack's experts, with exact ``pi``.

    Randomized systematic (Madow) probability-proportional-to-size sampling
    without replacement, with a take-all stratum.  Three parts, each of which
    is load-bearing:

    **Proportional to what.** The caller passes the census's per-expert
    routed-row counts. A uniform draw with the correct Horvitz-Thompson
    weights is also unbiased, but it carries more variance.

    **The take-all stratum.** With dispersed sizes, ``n * h_i / sum(h)``
    exceeds one for the largest experts.  Clipping that to one would leave
    ``sum(pi) < n`` and bias the estimate low.  Instead those experts are
    taken with certainty, removed from the frame, and the rest re-solved --
    iterated to a fixed point, which is ``pi_i = min(1, c*h_i)`` for the
    unique ``c`` with ``sum_i min(1, c*h_i) = n``.  The post-conditions
    asserted below (``sum(pi) == n``, every ``pi`` in ``[0, 1]``) are what
    make the Horvitz-Thompson estimator downstream exactly unbiased rather
    than approximately so.

    **The randomized order.** The frame is permuted from the seeded stream
    before the systematic pass.  This is not cosmetic: the practical variance
    estimator for this design (Hartley-Rao, which #290 applies to the prices)
    is derived for randomized-order systematic sampling and is not justified
    under expert-index or ``h``-sorted order.

    Determinism: the stream is keyed on ``(seed, stack)`` only, never on
    the sizes, so a small change of sizes perturbs the draw slightly instead
    of redrawing the whole stack.

    An expert with size 0 gets ``pi_e = 0`` and is never encoded.

    Returns the whole draw, including everything a variance estimate needs:
    ``units``, ``inclusion_probability`` (over the full frame), ``certainty``,
    ``permutation``, ``start``, ``size``, ``size_sha256``, ``frame_size``,
    ``random_draws`` and ``method``.
    """
    native = joint_quanta_rs.joint_quanta_engine()
    weights = dict(weights.items())  # Validate and price the same snapshot, including for custom mappings.
    if (type(n) is not int or type(seed) is not int or type(stack) is not str
            or any(type(k) is not str or (type(v) is not float and type(v) is not int)
                   for k, v in weights.items())):
        raise RuntimeError("PPS draw declined: expected string names, numeric weights and integer count and seed")
    names = sorted(weights)
    if not names:
        raise RuntimeError(f"stack {stack}: no unit to sample")
    try:
        sizes = {name: float(weights[name]) for name in names}
    except OverflowError as exc:
        raise RuntimeError(f"stack {stack}: size weights must be finite") from exc
    if any(not math.isfinite(value) for value in sizes.values()):
        raise RuntimeError(f"stack {stack}: size weights must be finite")
    if any(value < 0.0 for value in sizes.values()):
        raise RuntimeError(f"stack {stack}: a size weight is negative")
    digest = text_sha256hex("|".join(f"{name}={sizes[name]!r}" for name in names))
    want = n
    if want < 1:
        raise RuntimeError(f"stack {stack}: --stack-sample must be at least 1")

    frame = [name for name in names if sizes[name] > 0.0]
    zero = [name for name in names if sizes[name] <= 0.0]
    common = {"size": sizes, "size_sha256": digest, "seed": seed,
              "stack": stack, "frame_size": len(frame),
              "zero_size": zero}
    if want >= len(frame):
        return {**common, "units": list(frame), "method": "census",
                "inclusion_probability": {name: (1.0 if sizes[name] > 0.0 else 0.0)
                                          for name in names},
                "certainty": list(frame), "permutation": list(frame),
                "start": None, "random_draws": 0}

    pi, certain, order, start, random_draws, units = native.draw(list(sizes.values()), want, seed, stack)
    return {**common, "units": [names[i] for i in units],
            "method": "randomized_systematic_pps_with_take_all_v1",
            "inclusion_probability": dict(zip(names, pi)),
            "certainty": [names[i] for i in certain], "permutation": [names[i] for i in order],
            "start": start, "random_draws": random_draws}



def select_capture_groups(selection: Mapping, resolved: Mapping[str, list[str]],
                         *, where: str) -> list[str]:
    """The selected group keys, refusing any disagreement with this run's scope.

    The selection is checked against the grouping **this run** resolved, member
    for member.  A plan written against another model, stride or profile names
    a group whose membership differs here, and a partial group would leave the capture
    incomplete.
    """
    validate_capture_selection(selection, path=where)
    keys: list[str] = []
    for entry in selection["groups"]:
        key = entry["key"]
        members = sorted(entry["members"])
        if key not in resolved:
            raise RuntimeError(
                f"{where}: selection names anchor group {key!r}, which this "
                f"run's scope does not contain")
        if sorted(resolved[key]) != members:
            raise RuntimeError(
                f"{where}: anchor group {key!r} has members "
                f"{sorted(resolved[key])} here and {members} in the selection")
        keys.append(key)
    return keys


@dataclass(frozen=True)
class ExpertPopulation:
    """The packed expert population the bridge covers, and what it omits.

    ``members`` are the profile-declared per-expert projections inside the
    layer scope (``PackedExpertProjection``: the live 2-D view, its packed
    parent and its stack); ``declared`` is ``{stack: {qname: (rows, cols)}}``
    for the source projection; ``omitted_outside_layer_stride`` names the
    packed parameters the stride left out, so the payload can say which
    population was captured and which was not.
    """

    members: tuple
    declared: dict
    packed_in_scope: dict
    omitted_outside_layer_stride: dict

    @property
    def qnames(self) -> list[str]:
        return [member.qname for member in self.members]


def capture_group_key(name: str, *, profile, expert_members: Mapping) -> str:
    """Keep each routed stack or fused sibling group together."""
    member = expert_members.get(name)
    if member is not None:
        return f"s:{member.module_qname}"
    key = profile.fused_sibling_group(name) if profile is not None else None
    return f"g:{key}" if key else f"u:{name}"


def resolve_capture_groups(targets: Sequence[str], *, profile,
                          expert_members: Mapping) -> dict[str, list[str]]:
    """``{group key: sorted members}`` over ``targets``."""
    groups: dict[str, list[str]] = {}
    for name in targets:
        groups.setdefault(
            capture_group_key(name, profile=profile, expert_members=expert_members),
            []).append(name)
    for key in groups:
        groups[key].sort()
    return groups


def selected_capture_unit_names(selection, *, request, resolved) -> list[str]:
    """Use the same complete groups for preparation, traversal and publication."""
    where = f"--units {request.units}"
    if (selection.get("model", request.model) != request.model
            or selection.get("layer_stride", request.layer_stride) != request.layer_stride):
        raise CaptureSelectionError("--units model/layer_stride disagrees with this campaign")
    keys = select_capture_groups(selection, resolved, where=where)
    return sorted(name for key in keys for name in resolved[key])


def calibration_census(counts: Mapping[str, int], max_abs: Mapping[str, float], *,
                       args, groups: Mapping, dense_targets: Sequence[str],
                       expert_targets: Sequence[str], shapes: Mapping,
                       identity: Mapping, expert_projection=None, model_load_contract=None,
                       attention_implementation=None, capture_runtime=None,
                       pinned_roster=None) -> dict:
    """The whole capture scope, as one run that loaded the model saw it.

    Everything here is scope-wide and selection-independent, and it is here
    precisely so that no shard has to re-derive it and no two shards can
    disagree about it: the per-unit calibration row counts and activation
    maxima, the anchor grouping, the unit shapes a planner sizes rows with, the
    draw's own identity, and the producer's expert projection of every declared
    stack. ``pinned_roster`` (:func:`pinned_roster_block`) records a lifted-pin
    roster; a census without one carries no such key.
    """
    return {
        "schema": CENSUS_SCHEMA,
        **({"model_load_contract": model_load_contract,
            "attention_implementation": attention_implementation,
            "capture_runtime": capture_runtime} if model_load_contract is not None else {}),
        "model": str(args.model),
        "nsamples": int(args.nsamples),
        "seqlen": int(args.seqlen),
        "seed": int(identity.get("seed", args.seed)),
        **({"calibration_input": identity["calibration_input"]}
           if "calibration_input" in identity else {}),
        "layer_stride": int(args.layer_stride),
        # The draw itself, in the census: a census taken on a
        # different corpus or tokenizer is refused before any GPU is spent.
        "text_sha256": str(identity["text_sha256"]),
        "fit_ids_sha256": str(identity["fit_ids_sha256"]),
        "counts": {str(name): int(value) for name, value in sorted(counts.items())},
        "max_abs": {str(name): float(value) for name, value in sorted(max_abs.items())},
        "unit_shapes": {str(name): [int(dim) for dim in shape]
                        for name, shape in sorted(shapes.items())},
        "anchor_groups": {str(key): sorted(members)
                          for key, members in sorted(groups.items())},
        "dense_targets": sorted(dense_targets),
        "expert_targets": sorted(expert_targets),
        "expert_projection": expert_projection,
        **({"pinned_roster": pinned_roster} if pinned_roster is not None else {}),
    }


def load_calibration_census(path, *, request) -> dict:
    """Read a census and refuse one taken on a different draw or scope.

    ``request`` states the run's draw (``model``, ``nsamples``, ``seqlen``,
    ``seed``, ``layer_stride``, ``calibration_input_receipt``) and its pinned
    roster (``allow_pinned``, ``pinned_roster_only``). Every field is read, so
    a request that lacks one fails here instead of reading as unset.
    """
    census = json.loads(Path(path).read_text())
    if not isinstance(census, dict) or census.get("schema") != CENSUS_SCHEMA:
        raise RuntimeError(
            f"--calibration-census {path}: not a {CENSUS_SCHEMA} census")
    receipt = request.calibration_input_receipt
    seed = request.seed if receipt is None else receipt["provenance"]["seed"]
    for field, value in (("model", str(request.model)),
                         ("nsamples", int(request.nsamples)),
                         ("seqlen", int(request.seqlen)),
                         ("seed", seed),
                         ("layer_stride", int(request.layer_stride))):
        if census.get(field) != value:
            raise RuntimeError(
                f"--calibration-census {path}: {field} is {census.get(field)!r} "
                f"in the census and {value!r} in this run; the census must be "
                "the same draw over the same scope")
    _require_census_pinned_roster(census, request, path)
    counts = census.get("counts")
    maxima = census.get("max_abs")
    if not isinstance(counts, dict) or not counts:
        raise RuntimeError(f"--calibration-census {path}: names no unit count")
    if not isinstance(maxima, dict) or set(maxima) != set(counts):
        raise RuntimeError(
            f"--calibration-census {path}: its activation maxima do not cover "
            "exactly the units it counted")
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise RuntimeError(f"--calibration-census {path}: invalid calibration row count")
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in maxima.values()):
        raise RuntimeError(f"--calibration-census {path}: invalid activation maximum")
    return census


def require_census_draw(census: Mapping, identity: Mapping, *, where: str) -> None:
    """Refuse a census taken on another draw than this run's.

    ``load_calibration_census`` compares the arguments that *name* a draw;
    this compares the draw itself, which is the thing the identity is of. The
    two are different checks: the same ``--seed 0 --nsamples 32`` over a
    different corpus revision is a different calibration with identical flags.
    """
    if census.get("calibration_input") != identity.get("calibration_input"):
        raise RuntimeError(f"{where}: the census's calibration input receipt differs")
    for field in ("text_sha256", "fit_ids_sha256"):
        if str(census.get(field)) != str(identity[field]):
            raise RuntimeError(
                f"{where}: the census's {field} is {census.get(field)!r} and "
                f"this run's is {identity[field]!r}; they are different draws")


def census_token_counts(census: "Mapping | None", observed: Mapping[str, int]):
    """``(max, min)`` calibration rows over the capture scope, verified.

    Without a census this is the run's own observation, which is what a
    whole-scope campaign measures.  With one it is the **scope's** maximum and
    minimum, and every unit this run actually hooked is checked against the
    census row for it first: the census is a measurement another invocation of
    this same stage published, and a shard that disagrees with it about its own
    units is not measuring the draw the census describes.  That check is what
    makes a sharded campaign's ``fit_tokens`` the whole scope's -- and therefore
    equal to the monolith's -- without any shard asserting a count it did not
    see (principle 14).

    A **derived** census (``mtp_extension``: the GLM MTP layer's census;
    ``attention_extension``: the scoped attention census; each covers units
    the body never ran over the body's draw) takes the pair
    from the hash-bound base census it names instead, because the capture
    identity it carries is the base draw's. The run's own rows are still
    checked against the derived census's counts.
    """
    if census is None:
        if not observed:
            return 0, 0
        return max(observed.values()), min(observed.values())
    counts = census["counts"]
    base = _derived_census_base(census)
    missing = sorted(set(observed) - set(counts))
    if missing:
        raise RuntimeError(
            "calibration census does not cover units this run captured: "
            + ", ".join(missing))
    disagree = sorted(name for name, value in observed.items()
                      if int(counts[name]) != int(value))
    if disagree:
        raise RuntimeError(
            "calibration census disagrees with this run's observed rows for "
            + ", ".join(f"{name} (census {counts[name]}, observed {observed[name]})"
                        for name in disagree))
    if base is not None:
        return census_token_counts(base, {})
    return max(counts.values()), min(counts.values())


@functools.lru_cache(maxsize=4)
def _bound_base_census(path: str, sha256: str):
    from .glm_census_inputs import read_bound_json

    return read_bound_json(path, sha256)[0]


def _derived_census_base(census: Mapping):
    """The base census a derived census names, or None for a body census.

    The base is bound by its bytes and must describe the same draw
    (:func:`require_census_draw`'s fields); an extension of another schema is
    refused rather than read as a body census.
    """
    present = [key for key in ("mtp_extension", "attention_extension")
               if census.get(key) is not None]
    if len(present) > 1:
        raise RuntimeError(
            f"calibration census carries two derived extensions {present!r}")
    if not present:
        return None
    from .glm_census_inputs import ATTENTION_CENSUS_EXTENSION_SCHEMA, CENSUS_EXTENSION_SCHEMA

    schemas = {"mtp_extension": CENSUS_EXTENSION_SCHEMA,
               "attention_extension": ATTENTION_CENSUS_EXTENSION_SCHEMA}
    extension = census[present[0]]
    if extension.get("schema") != schemas[present[0]]:
        raise RuntimeError(
            f"calibration census carries an unknown extension {extension.get('schema')!r}")
    ref = extension["base_census"]
    base = _bound_base_census(str(ref["path"]), str(ref["sha256"]))
    for field in ("text_sha256", "fit_ids_sha256"):
        if str(base.get(field)) != str(census.get(field)):
            raise RuntimeError(
                f"derived census names a base census of another draw: its {field} is "
                f"{base.get(field)!r} and the derived census's is {census.get(field)!r}")
    return base


def census_max_abs(census: Mapping, observed: Mapping[str, float]) -> dict[str, float]:
    """The scope's calibration maxima, with this run's own units verified.

    Same rule as :func:`census_token_counts`, for the other unconditional
    output of the same hook: the value used is the scope's, and a run whose own
    observation disagrees with the census about a unit it hooked is refusing,
    not adopting.
    """
    maxima = census["max_abs"]
    missing = sorted(set(observed) - set(maxima))
    if missing:
        raise RuntimeError(
            "calibration census has no activation maximum for units this run "
            "captured: " + ", ".join(missing))
    disagree = sorted(name for name, value in observed.items()
                      if float(maxima[name]) != float(value))
    if disagree:
        raise RuntimeError(
            "calibration census disagrees with this run's observed activation "
            "maximum for " + ", ".join(
                f"{name} (census {maxima[name]!r}, observed {observed[name]!r})"
                for name in disagree))
    return {str(name): float(value) for name, value in maxima.items()}


def capture_layer_scope(names, layer_stride: int) -> list[str]:
    """The same explicit layer scope for supported and unsupported units."""
    if layer_stride <= 1:
        return list(names)
    from .qnames import DOTTED_LAYER_QNAME

    selected = []
    for name in names:
        match = DOTTED_LAYER_QNAME.search(name)
        if match is None or int(match.group(1)) % layer_stride == 0:
            selected.append(name)
    return selected


#: The census block that records a lifted-pin roster (PQ #1843). Absent from a
#: census taken without ``--allow-pinned``, so a body census is byte-identical.
PINNED_ROSTER_SCHEMA = "prismaquant.calibration_census.pinned_roster.v1"


#: The canonical ``--allow-pinned`` spelling of the GLM scoped attention roster
#: (PQ #1842, #2579): every KDA and MLA Linear, kv_b_proj among them, except
#: the DSA indexer, which stays pinned (no AURA cotangent). Census and
#: allocation read one spelling, so a lift never shrinks silently.
GLM_ATTENTION_ALLOW_PINNED = (
    "self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.b_proj,f_a_proj,"
    "f_b_proj,self_attn.g_a_proj,self_attn.g_b_proj,self_attn.o_proj,self_attn.q_a_proj,"
    "self_attn.q_b_proj,self_attn.kv_a_proj_with_mqa,self_attn.kv_b_proj"
)


@dataclass(frozen=True)
class CaptureRoster:
    """The Linears a campaign captures, the pins it keeps and the pins it lifts.

    ``dense`` is the non-expert roster before the layer stride;
    ``pinned`` the Linears the profile keeps out of it (pins and
    ``probe_linear_exclude_extra`` matches); ``lifted`` the kept-out Linears
    ``--allow-pinned`` put back into ``dense``.
    """

    dense: tuple
    pinned: tuple
    lifted: tuple


def capture_roster(linear_names, profile, *, allow_pinned=None,
                    pinned_roster_only: bool = False, head_admitted: bool = False) -> CaptureRoster:
    """The campaign's non-expert roster from its dense owner names (PQ #1843).

    Without ``allow_pinned`` this is the ordinary campaign roster.
    Exclude the embeddings, the profile's pins and its
    ``probe_linear_exclude_extra`` matches. ``allow_pinned`` lifts a Linear
    the profile keeps out by either rule when its name contains one of the
    tokens, with the allocator's grammar and ``token in qname`` semantics
    (``fixed_head.parse_allow_pinned``), so a
    census and the allocation that consumes it read one spelling. Both rules
    must yield to an explicit token: GLM keeps attention out by pin and by
    exclude-extra alike, because its construction runtime builds attention
    with ``quant_config=None`` (principle 9). Pricing such a unit reports a
    serving gap; export still refuses its unbacked route.
    ``pinned_roster_only`` keeps only the lifted Linears: the roster of a
    scoped campaign over units the body campaign does not capture (GLM
    attention). A token that lifts nothing refuses, so a misspelled token
    cannot shrink the roster silently.

    The caller controls admission of the output head.
    """
    from .fixed_head import is_lm_head_name, parse_allow_pinned

    tokens = parse_allow_pinned(allow_pinned)
    if pinned_roster_only and not tokens:
        raise ValueError("--pinned-roster-only requires --allow-pinned")
    extra = profile.probe_linear_exclude_extra()
    dense, pinned, lifted, used = [], [], [], set()
    for name in linear_names:
        if is_lm_head_name(name, profile):
            if head_admitted and not pinned_roster_only:
                dense.append(name)
            continue
        if "embed" in name:
            continue
        if profile.is_pinned_name(name) or (extra and re.search(extra, name)):
            hits = [token for token in tokens if token in name]
            if not hits:
                pinned.append(name)
                continue
            used.update(hits)
            lifted.append(name)
            dense.append(name)
            continue
        if not pinned_roster_only:
            dense.append(name)
    unused = [token for token in tokens if token not in used]
    if unused:
        raise ValueError(f"--allow-pinned tokens lift no profile-pinned Linear: {unused}")
    return CaptureRoster(dense=tuple(dense), pinned=tuple(pinned), lifted=tuple(lifted))


def pinned_roster_block(request, roster: CaptureRoster):
    """The census's record of a lifted-pin roster, or None without a lift."""
    from .fixed_head import parse_allow_pinned

    tokens = parse_allow_pinned(request.allow_pinned)
    if not tokens:
        return None
    return {"schema": PINNED_ROSTER_SCHEMA, "allow_pinned": list(tokens),
            "pinned_roster_only": bool(request.pinned_roster_only),
            "lifted": sorted(roster.lifted)}


def _require_census_pinned_roster(census: Mapping, request, path) -> None:
    """Refuse a census whose lifted-pin roster is not this run's."""
    from .fixed_head import parse_allow_pinned

    block = census.get("pinned_roster")
    tokens = list(parse_allow_pinned(request.allow_pinned))
    only = bool(request.pinned_roster_only)
    if block is None and not tokens:
        return
    if block is not None and block.get("schema") != PINNED_ROSTER_SCHEMA:
        raise RuntimeError(
            f"--calibration-census {path}: unknown pinned roster {block.get('schema')!r}")
    census_tokens = [] if block is None else list(block.get("allow_pinned") or [])
    census_only = False if block is None else bool(block.get("pinned_roster_only"))
    if census_tokens != tokens or census_only != only:
        raise RuntimeError(
            f"--calibration-census {path}: its roster lifts {census_tokens!r} "
            f"(pinned roster only: {census_only}) and this run lifts {tokens!r} "
            f"(pinned roster only: {only}); the census must be the same scope")


def require_capture_population(model, profile, layer_stride: int) -> ExpertPopulation:
    """Require a declared split for every routed parameter in the selected layers."""
    from .routed_experts import (
        profile_declared_packed_expert_projections,
        profile_declared_routed_expert_targets,
    )
    from .expert_projection import declared_stacks_from_members

    parameters = dict(model.named_parameters())
    packed = {
        name: tuple(parameters[name].shape)
        for name in profile_declared_routed_expert_targets(model, profile)
        if name in parameters and parameters[name].ndim == 3
    }
    in_scope = capture_layer_scope(packed, layer_stride)
    selected = set(in_scope)
    omitted = {name: packed[name] for name in packed if name not in selected}
    if not in_scope:
        return ExpertPopulation(members=(), declared={}, packed_in_scope={},
                                omitted_outside_layer_stride=omitted)
    members = [
        member for member in profile_declared_packed_expert_projections(model, profile)
        if member.packed_qname in selected
    ]
    covered = {member.packed_qname for member in members}
    # The same input-kind roster ``capture_activation_statistics`` derives from; a
    # packed parameter the derivation cannot feed is one the bridge does not
    # cover, and it is named here rather than discovered mid-capture.
    supported_kinds = {"gate_up_proj", "down_proj"}
    uncovered = sorted(
        name for name in in_scope
        if name not in covered or name.rsplit(".", 1)[-1] not in supported_kinds)
    if uncovered:
        raise RuntimeError(
            "Capture cannot cover the packed expert population: "
            + ", ".join(f"{name} {packed[name]}" for name in uncovered)
            + ". The producer bridge covers only profile-declared gate_up/down "
            "splits into per-expert 2-D projections; refusing an incomplete "
            "dense-only capture (PrismaQuant #183).")
    return ExpertPopulation(
        members=tuple(members), declared=declared_stacks_from_members(members),
        packed_in_scope={name: packed[name] for name in in_scope},
        omitted_outside_layer_stride=omitted)
