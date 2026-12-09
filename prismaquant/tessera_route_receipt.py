"""The priced-vs-served route gate for the Tessera lane (#136, Tessera #126).

Scoped census v2 replays the producer's observations and exact allocation
against the artifact's config and manifest. It binds price projections to the
card build and compares each owner's actual launch to the current
scoped cells (``SCOPED_LANE_SCHEMAS``) at the exact
image/mode/residency. A decoder used as a dense fallback
may be a legitimate routed-MoE launch only where that cell explicitly says so.
There is no global substitute veto for scoped rows. Legacy flat rows below
retain the historical v4 check and can never acquire fabricated scope.

Tessera's runtime contract publishes, per native extension, what a serve
does when the ``.so`` cannot build (``native_extensions[].when_unavailable``,
contract v7): resident mode keeps serving on a NAMED substitute decoder and
stamps it on every route record.  The field exists so "a receipt must never
claim the native decoder for a serve that took the" fallback -- but nothing
in PrismaQuant read it, so a shipcard could price ``TESSERA_NVFP4`` W4A4
while a serve produced every number on ``torch_materialize_stock`` with
nothing refusing.

The legacy path reads historical ``{route, decoder}`` row arrays. The
current producer tool remains Tessera-owned (``lane_specs/tessera.json``),
and its complete v2 object must use the scoped path above. The legacy
comparison refuses on:

* no records at all (an absent census is not a clean bill);
* any record without a decoder (a decoder-less row read as native is the
  hole that existed before this gate);
* any record whose decoder is a KNOWN substitute -- derived from the pinned
  contract's ``when_unavailable`` via
  :func:`substitute_decoders_from_contract_answer`, never hardcoded here;
* served-vs-priced route disagreement in either direction (a number whose
  units rode a route other than the one they were priced on is not a
  result).

Stdlib only, no torch: the shipcard replays this at publication through
``prismaquant.shipcard``, which is stdlib-only by contract.

What the legacy path does not do: its old row protocol carries no matched
cell launch, so that path cannot assert "this ran native" -- it
refuses every substitute the pin names and stamps the served decoder set it
observed, which is the positive claim the receipt carries.  Coverage
strictness is uncalibrated against a real serve (nothing has been served
yet on this side): both directions refuse, and relaxing either needs a
measured serve, not an argument.
"""
from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence
from .checkpoint_identity import (
    CHECKPOINT_IDENTITY_FIELDS, checkpoint_identity_from_snapshot, parse_checkpoint_identity,
)
from .digests import INSERTION_ASCII_SPACED_LAX, bytes_sha256hex, canonical_json_sha256_normalized, text_sha256hex


class TesseraRouteReceiptError(ValueError):
    """The route census is missing, malformed, or disagrees with the price."""


def substitute_decoders_from_contract_answer(
    answer: Mapping[str, Any],
) -> tuple[str, ...]:
    """Every substitute decoder the pinned answer names, sorted.

    Derived from ``native_extensions[].when_unavailable[].decoder`` (nulls
    dropped: a refused serve has no decoder to detect).  The gate reads this
    set rather than a hardcoded name, so a runtime that renames its fallback
    moves the gate instead of passing silently -- and the dev-pin's answer
    refusal is what keeps the transcription honest.
    """
    try:
        rows = answer["native_extensions"]
    except (KeyError, TypeError) as exc:
        raise TesseraRouteReceiptError(
            "the contract answer carries no native_extensions table"
        ) from exc
    decoders = set()
    for row in rows:
        behaviours = row.get("when_unavailable") if isinstance(
            row, Mapping) else None
        if not isinstance(behaviours, Mapping):
            continue
        for behaviour in behaviours.values():
            decoder = behaviour.get("decoder") if isinstance(
                behaviour, Mapping) else None
            if isinstance(decoder, str) and decoder:
                decoders.add(decoder)
    return tuple(sorted(decoders))


def parse_route_records(
    records: Any,
    *,
    where: str = "route records",
) -> list[dict[str, Any]]:
    """Fail-closed read of census rows into ``{route, decoder, count}``.

    Each row must carry a non-empty ``route`` and a non-empty ``decoder``;
    ``count`` is carried when present (a non-negative integer) and ``None``
    otherwise. Unrelated extra keys remain legacy-compatible, but explicit
    runtime/owner/phase fields refuse: flattening them would discard scope.
    """
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise TesseraRouteReceiptError(
            f"{where} must be a sequence of route rows")
    parsed: list[dict[str, Any]] = []
    for index, row in enumerate(records):
        at = f"{where}[{index}]"
        if not isinstance(row, Mapping):
            raise TesseraRouteReceiptError(f"{at} must be an object")
        if set(row) & {"runtime", "runtime_image", "execution_mode", "structure",
                       "residency", "phase", "owner", "record_owner"}:
            raise TesseraRouteReceiptError(
                f"{at}: scoped runtime observations require the complete v2 census; "
                "legacy flattening cannot retain or validate their scope")
        route, decoder = row.get("route"), row.get("decoder")
        if not isinstance(route, str) or not route:
            raise TesseraRouteReceiptError(
                f"{at} carries no route name; a row that cannot say which "
                "route it rode is not evidence for any of them")
        if not isinstance(decoder, str) or not decoder:
            raise TesseraRouteReceiptError(
                f"{at} carries no decoder for route {route!r}; a "
                "decoder-less row read as native is the hole this gate "
                "exists to close")
        count = row.get("count")
        if count is not None and (
                isinstance(count, bool) or not isinstance(count, int)
                or count < 0):
            raise TesseraRouteReceiptError(
                f"{at} carries count {count!r}, not a non-negative integer")
        parsed.append({"route": route, "decoder": decoder, "count": count})
    return parsed


def check_route_receipt(
    *,
    priced_routes: Sequence[str],
    route_records: Sequence[Mapping[str, Any]],
    substitute_decoders: Sequence[str],
) -> dict[str, Any]:
    """Priced-vs-served comparison.  Returns the verdict; never raises it.

    Malformed INPUTS (nothing priced, no known substitute, malformed rows)
    raise: a gate constructed so it cannot detect anything must not return a
    verdict.  A well-formed census that DISAGREES returns
    ``passed: False`` with the disagreement itemised.
    """
    priced = [str(r) for r in (priced_routes or ())]
    if not priced or any(not r for r in priced):
        raise TesseraRouteReceiptError(
            "the artifact priced no routes, so there is nothing to compare "
            "a serve against; name the priced routes explicitly")
    substitutes = [str(d) for d in (substitute_decoders or ())]
    if not substitutes or any(not d for d in substitutes):
        raise TesseraRouteReceiptError(
            "the gate knows no substitute decoder, so every serve would "
            "pass; derive the set from the pinned contract answer "
            "(substitute_decoders_from_contract_answer)")
    records = parse_route_records(list(route_records))

    verdict: dict[str, Any] = {
        "priced_routes": sorted(set(priced)),
        "served_routes": sorted({row["route"] for row in records}),
        "served_decoders": sorted({row["decoder"] for row in records}),
        "substitute_hits": sorted(
            {row["decoder"] for row in records
             if row["decoder"] in substitutes}),
        "unserved_priced": sorted(
            set(priced) - {row["route"] for row in records}),
        "unpriced_served": sorted(
            {row["route"] for row in records} - set(priced)),
        "n_records": len(records),
    }
    reasons: list[str] = []
    if not records:
        reasons.append("the serve emitted no route records")
    if verdict["substitute_hits"]:
        reasons.append(
            "served on substitute decoder(s) "
            f"{verdict['substitute_hits']}: the priced routes were not the "
            "routes that ran")
    if verdict["unserved_priced"]:
        reasons.append(
            f"priced route(s) never served: {verdict['unserved_priced']}")
    if verdict["unpriced_served"]:
        reasons.append(
            f"served route(s) never priced: {verdict['unpriced_served']}")
    verdict["passed"] = not reasons
    verdict["detail"] = ("route census agrees: "
                         f"{verdict['served_routes']} on "
                         f"{verdict['served_decoders']}"
                         if verdict["passed"]
                         else "route census REFUSED: " + "; ".join(reasons))
    return verdict


SCOPED_CENSUS_SCHEMA = "tessera.serving.route_census/2"
RANK_CENSUS_SCHEMA = "tessera.rank-census/1"
# The two forwards in this producer schema; future phases require review.
CENSUS_PHASE_REGIMES = {"decode": "decode", "prefill": "batch"}
_SIDECARS = {"config.json": "config_json", "tessera_serving_manifest.json": "manifest_json"}


def _require(condition, message):
    if not condition:
        raise TesseraRouteReceiptError(message)


def _object(value, where):
    _require(isinstance(value, Mapping), f"{where} must be an object")
    return value


def parse_census_json(text, *, where):
    """Preserve exact input bytes separately; refuse ambiguous duplicate keys."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"{where}: duplicate JSON key {key!r}")
            result[key] = value
        return result
    _require(isinstance(text, str), f"{where} must retain exact UTF-8 JSON text")
    try:
        return json.loads(text, object_pairs_hook=unique)
    except ValueError as exc:
        raise TesseraRouteReceiptError(f"{where}: {exc}") from exc


def _current_scoped_contract():
    """Parse the packaged contract only after the serving pin binds the bytes read (#6080, #6118)."""
    from dataclasses import replace
    from importlib.resources import as_file
    from . import tessera_runtime_contract as runtime
    from .lane_eligibility import LaneContractSnapshot
    from .tessera_serving_runtime_pin import (
        TesseraServingRuntimePinError, load_tessera_serving_runtime_pin, require_exact_tessera_runtime_pin)
    try:
        with as_file(runtime.contract_path()) as path:
            raw = path.read_bytes()
    except OSError as exc:
        raise TesseraServingRuntimePinError(
            f"cannot read the installed Tessera runtime contract, so the pin cannot be verified: {exc}") from exc
    require_exact_tessera_runtime_pin(load_tessera_serving_runtime_pin(), installed_contract_sha256=bytes_sha256hex(raw))
    snapshot = LaneContractSnapshot.from_bytes(raw, str(path))
    return replace(snapshot.eligibility, runtime_version=""), snapshot.published_formats


#: The one rule for a flat legacy census on a box with a current runtime,
#: applied by `shipcard.verify` and by `make_route_census_record` alike
#: (RobTand/prismaquant#214): cells of the scoped schema attest an image,
#: mode and residency the flat rows never recorded, so they cannot attest
#: the rows.  Flat rows stay acceptable only where no ``tessera`` is
#: installed to publish a current table.
FLAT_CENSUS_REFUSAL = ("current {schema} cells cannot attest an unbound legacy "
                       "flat census; a serve on this runtime is received as "
                       "route_census/2 with its binding")


def current_table_refuses_flat_census():
    """The refusal text for an unbound flat census, or ``None`` if acceptable.

    ``None`` means either no ``tessera`` is installed (a historical, unscoped
    card does not acquire a runtime dependency) or the installed table is not
    of the scoped schema.  A contract that is present but unreadable or unpinned raises
    (``ValueError``/``OSError``) for the caller to report -- it is not a pass.
    """
    from . import lane_eligibility as lane
    try:
        table, _formats = _current_scoped_contract()
    except ModuleNotFoundError:
        return None
    if table.schema in lane.SCOPED_LANE_SCHEMAS:
        return FLAT_CENSUS_REFUSAL.format(schema=table.schema)
    return None


def _declared_projections(scheme, where):
    """Decode the sidecar's explicit role rows, never guess a packed slice."""
    structure = scheme.get("structure", "dense")
    _require(structure in {"dense", "routed_moe"}, f"{where}: unsupported structure")
    if structure == "routed_moe":
        experts = scheme.get("experts")
        _require(type(experts) is int and experts > 0, f"{where}: invalid experts")
        groups = _object(scheme.get("groups"), where + ".groups")
        _require(bool(groups), f"{where}: empty groups")
    else:
        experts, groups = 1, {None: scheme}
    declarations = {}
    for group, spec in groups.items():
        _object(spec, f"{where}.{group}")
        roles, columns = spec.get("roles"), spec.get("columns")
        _require(isinstance(roles, list) and roles and type(columns) is int and columns > 0,
                 f"{where}: nonempty roles and positive columns required")
        rates = spec.get("q256")
        rates = rates if isinstance(rates, list) else [rates] * len(roles)
        _require(len(rates) == len(roles) and all(type(q) is int and q > 0 for q in rates),
                 f"{where}: role rates are missing or malformed")
        row_sum = 0
        for index, role in enumerate(roles):
            _require(isinstance(role, list) and len(role) == 2 and
                     isinstance(role[0], str) and role[0] and type(role[1]) is int and role[1] > 0,
                     f"{where}: invalid role declaration")
            row_sum += role[1]
            for expert in range(experts):
                key = (expert if structure == "routed_moe" else None, group, role[0])
                _require(key not in declarations, f"{where}: duplicate projection {key}")
                declarations[key] = {"rows": role[1], "cols": columns, "q256": rates[index],
                                     "grid": scheme.get("grid"), "family": scheme.get("family")}
        _require(spec.get("rows") == row_sum, f"{where}: role rows differ from group rows")
    return structure, declarations


def _priced_projection_population(binding, build, formats):
    from dataclasses import replace
    from .activation_operators import candidate_activation, checkpoint_method, resolve_activation_contract
    from .layer_config import canonicalize_assignment, layer_config_entries, strip_weight
    from .lane_eligibility import ServingContext, resolve_payload_rung
    from .output_head import GLM5_NEXT_CHECKPOINT_HEAD, GLM5_NEXT_SERVING_HEAD, is_glm5_next
    from .tessera_serving_scope import ServingTarget, recipe_serving_metadata, serving_scope_tp_degree
    recipe = _object(parse_census_json(binding.get("layer_config_json"), where="layer_config_json"), "recipe")
    _require(build.get("layer_config_sha") == text_sha256hex(binding["layer_config_json"]),
             "exact recipe text differs from independent card.build.layer_config_sha")
    entries = layer_config_entries(recipe, where="receipt recipe")
    names = [strip_weight(name) for name in entries if name != "__prismaquant__"]
    _require(len(names) == len(set(names)), "recipe has duplicate normalized price units")
    assignment = canonicalize_assignment(entries)
    selected = {name: fmt for name, fmt in assignment.items() if fmt.startswith("TESSERA_")}
    _require(bool(selected), "recipe has no Tessera-selected price units")
    metadata = recipe_serving_metadata(recipe)
    scope = _object(metadata.get("tessera_serving_scope"), "recipe serving scope")
    _require(canonical_json_sha256_normalized(scope, where="Tessera serving scope") ==
             build.get("tessera_serving_scope_sha256") and scope["target"] == build.get("tessera_serving_target"),
             "recipe serving scope differs from independent card.build scope digest or target")
    tp_degree = serving_scope_tp_degree(scope)
    target = ServingTarget(**_object(scope["target"], "scope.target"))
    contexts = _object(scope["by_unit"], "scope.by_unit")
    config = _object(parse_census_json(binding.get("config_json"), where="config_json"), "config")
    head_unit = GLM5_NEXT_CHECKPOINT_HEAD
    glm_head = is_glm5_next(config.get("model_type"), config.get("architectures"))
    head_aliases = {GLM5_NEXT_CHECKPOINT_HEAD, GLM5_NEXT_SERVING_HEAD}
    if glm_head:
        head_units = head_aliases & assignment.keys()
        _require(len(head_units) <= 1, f"ambiguous output head aliases in recipe: {sorted(head_units)}")
        priced_head_units = head_aliases & selected.keys()
        context_head_units = {name for name in contexts if strip_weight(name) in head_aliases}
        _require(len(head_units | context_head_units) <= 1 and priced_head_units <= context_head_units,
                 "output head price and context aliases disagree or are ambiguous")
        head_unit = next(iter(head_units), head_unit)
    manifest = _object(parse_census_json(binding.get("manifest_json"), where="manifest_json"), "manifest")
    _require("export_partition" not in manifest, "partition sidecars are not an assembled artifact")
    quant = _object(config.get("quantization_config"), "quantization_config")
    schemes = {}
    for key, group in _object(quant.get("config_groups"), "config_groups").items():
        _object(group, f"config_groups.{key}")
        targets = group.get("targets")
        _require(group.get("format") == "TESSERA" and isinstance(targets, list) and targets,
                 f"config_groups.{key}: exact Tessera targets required")
        for owner in targets:
            _require(isinstance(owner, str) and owner and owner not in schemes,
                     f"config_groups.{key}: duplicate or malformed owner")
            schemes[owner] = _object(group.get("scheme"), f"scheme.{owner}")
    modules = _object(manifest.get("modules"), "manifest.modules")
    _require(bool(schemes) and set(modules) == set(schemes), "config/manifest owner populations differ")
    by_unit, owners = {}, {}
    for owner, scheme in schemes.items():
        structure, expected = _declared_projections(scheme, owner)
        module = _object(modules[owner], f"manifest.{owner}")
        _require(module.get("structure", structure) == structure and
                 all(module.get(field) == scheme.get(field) for field in ("family", "grid")),
                 f"{owner}: manifest family/grid/structure differs from config")
        if structure == "routed_moe":
            _require(module.get("experts") == scheme["experts"], f"{owner}: expert population differs")
        roles = module.get("roles")
        _require(isinstance(roles, list) and roles, f"{owner}: manifest has no projections")
        seen, owner_units, operators = set(), [], set()
        for role in roles:
            _object(role, f"{owner} projection")
            key = (role.get("expert"), role.get("group"), role.get("role"))
            _require(key in expected and key not in seen, f"{owner}: extra or duplicate projection {key}")
            seen.add(key)
            _require(all(role.get(field) == value for field, value in expected[key].items()),
                     f"{owner}: projection {key} differs from declared shape/grid/rung")
            source = role.get("source_tensor", role.get("tensor"))
            _require(isinstance(source, str) and source.endswith(".weight"), f"{owner}: missing source tensor")
            _require(role.get("tensor") == source, f"{owner}: projected/packed source aliases are unsupported")
            if structure == "routed_moe":
                _require(role.get("source_layout") == "unpacked_per_expert" and
                         role.get("source_slice") == {"expert": role["expert"], "selector": "whole", "transpose": False},
                         f"{owner}: packed/aggregate source projection is unsupported")
            unit = strip_weight(source)
            if glm_head and (unit in head_aliases or owner == GLM5_NEXT_SERVING_HEAD):
                _require(unit in head_aliases and owner == GLM5_NEXT_SERVING_HEAD
                         and structure == "dense", f"{owner}: output head owner differs from the checkpoint head")
                unit = head_unit
            _require(unit in selected and unit not in by_unit, f"{owner}: unpriced or duplicate source projection {unit}")
            context = ServingContext(**_object(contexts.get(unit), f"scope.by_unit.{unit}"))
            family, _k, rate = resolve_payload_rung(selected[unit], formats)
            _require(family in formats and rate == role["q256"] and formats[family].get("grid") == role["grid"],
                     f"{unit}: price family/grid/rung differs from written projection")
            operator = resolve_activation_contract(family, candidate_activation(selected[unit]))
            _require(replace(context, activation_contract=None) == target.context(structure)
                     and context.activation_contract in (None, operator),
                     f"{unit}: price context differs from artifact structure/target or activation_contract")
            for record in (scheme, module):
                written = record.get("activation_contract", resolve_activation_contract(family))
                _require(written == operator, f"{unit}: written activation_contract differs from assignment")
            operators.add(operator)
            by_unit[unit] = {"owner": owner, "format": selected[unit], "context": context.as_dict(),
                             "rows": role["rows"], "columns": role["cols"], "payload_family": family,
                             "activation_contract": operator}
            owner_units.append(unit)
        _require(seen == set(expected), f"{owner}: missing declared projections")
        _require(len(operators) == 1, f"{owner}: activation_contract differs across projections")
        owners[owner] = {"structure": structure, "family": scheme["family"], "units": sorted(owner_units)}
    _require(set(by_unit) == set(selected), "not every Tessera-selected price unit has an artifact projection")
    _require(quant.get("quant_method") == checkpoint_method(row["activation_contract"] for row in by_unit.values()),
             "artifact quant_method differs from assigned activation contracts")
    return target, tp_degree, by_unit, owners


def _census_rank_observations(census, tp_degree, target, records):
    if "topology" not in census and "ranks" not in census:
        _require(tp_degree == 1, f"census TP{tp_degree} requires explicit world and rank evidence")
        return [records]
    topology = _object(census.get("topology"), "census TP topology")
    degrees = (topology.get("observed_world_size"), topology.get("requested_tensor_parallel_size", tp_degree))
    _require(all(type(degree) is int and degree == tp_degree for degree in degrees),
             f"census TP observed/requested world {degrees} differs from recipe TP{tp_degree}")
    ranks = census.get("ranks")
    _require(isinstance(ranks, list) and len(ranks) == tp_degree,
             f"census TP rank coverage differs from recipe TP{tp_degree}")
    by_rank = {}
    for row in ranks:
        row = _object(row, "census TP rank")
        rank, world = row.get("rank"), row.get("world_size")
        _require(row.get("schema") == RANK_CENSUS_SCHEMA and type(world) is int and world == tp_degree
                 and type(rank) is int and 0 <= rank < tp_degree and rank not in by_rank,
                 f"census TP rank identity or world differs from recipe TP{tp_degree}")
        _require(row.get("platform_token") == target.platform and row.get("runtime_image") == target.runtime_image,
                 f"census TP rank {rank} differs from recipe platform or image")
        by_rank[rank] = _object(row.get("records"), f"census TP rank {rank} records")
        _require(by_rank[rank].keys() == CENSUS_PHASE_REGIMES.keys(),
                 f"census TP rank {rank} must cover both driven phases")
    _require(by_rank[0] == records, "census TP rank 0 records differ from the top-level records")
    return [by_rank[rank] for rank in range(tp_degree)]


def _check_runtime_image_declaration(census, requested):
    """Replay the launcher's carried declaration through its pure Tessera owner.

    Supply only the receipt's inputs to the public metadata owner, never this
    publisher's environment or Docker daemon.
    """
    from tessera import image_metadata

    _require("runtime_image_declaration" in census,
             "image_declaration_missing: legacy v2 census has only an operator-asserted "
             "runtime image; rerun the census under a declaring launcher")
    declaration = _object(census["runtime_image_declaration"], "runtime_image_declaration")
    _require(declaration.get("schema") == image_metadata.DECLARATION_SCHEMA and
             declaration.get("source") == image_metadata.DECLARATION_SOURCE and
             declaration.get("env") == [image_metadata.CENSUS_IMAGE_ENV,
                                         image_metadata.CENSUS_DECLARATION_ENV],
             "image_declaration_unsupported: unsupported declaration schema/source/env")
    image = declaration.get("image")
    _require(isinstance(image, str) and bool(image),
             "image_declaration_unreadable: missing declared image")
    record = _object(declaration.get("record"), "runtime_image_declaration.record")
    # JSON shape guards: a string is not a RepoDigests list, and an omitted
    # or false-like refused value is not an explicit non-refusal.
    _require(type(record.get("refused")) is bool,
             "image_declaration_unreadable: record.refused must be boolean")
    digests = record.get("repo_digests")
    _require(isinstance(digests, list) and all(isinstance(digest, str) for digest in digests),
             "image_declaration_unreadable: record.repo_digests must be a string list")
    try:
        replay = image_metadata.declared_reference(requested, env={
            image_metadata.CENSUS_IMAGE_ENV: image,
            image_metadata.CENSUS_DECLARATION_ENV: INSERTION_ASCII_SPACED_LAX.text(dict(record)),
        })
    except image_metadata.RuntimeImageError as exc:
        raise TesseraRouteReceiptError(f"{exc.payload['reason']}: {exc}") from exc
    _require(declaration == replay,
             "image_declaration_unsupported: carried declaration differs from supported owner replay")


def check_scoped_route_receipt(census, layer_config_json, *, build, checkpoint_snapshot):
    """Replay v2 observations against current cells and independent artifact anchors.

    Nonidentity checkpoint/runtime mappings and packed source projections are
    explicit unsupported boundaries, never inferred from a similar name.
    """
    from . import lane_eligibility as lane
    from .tessera_runtime_contract import pinned_tensor_parallel_limits, tp_world_admission
    try:
        _object(census, "route census")
        _object(build, "card.build")
        _require(census.get("schema") == SCOPED_CENSUS_SCHEMA, "unknown scoped census schema")
        identity = parse_checkpoint_identity(census.get("checkpoint_identity"))
        expected = checkpoint_identity_from_snapshot(checkpoint_snapshot)
        changed = [field for field in CHECKPOINT_IDENTITY_FIELDS if identity.get(field) != expected.get(field)]
        _require(not changed, f"census checkpoint_identity differs from the artifact in {', '.join(changed)}")
        read_artifact_file = checkpoint_snapshot["read_artifact_file"]
        artifact_bytes = {name: read_artifact_file(name) for name in _SIDECARS}
        _require(census.get("checkpoint_sidecars") ==
                 {name: bytes_sha256hex(raw) for name, raw in artifact_bytes.items()},
                 "census checkpoint sidecar seals differ from independent artifact files")
        binding = {field: artifact_bytes[name].decode("utf-8") for name, field in _SIDECARS.items()}
        binding["layer_config_json"] = layer_config_json
        table, formats = _current_scoped_contract()
        _require(table.present and table.schema in lane.SCOPED_LANE_SCHEMAS,
                 f"scoped census needs a scoped eligibility table; got {table.schema!r}; "
                 "legacy cells attest no image")
        target, tp_degree, units, owners = _priced_projection_population(binding, build, formats)
        _require(census.get("runtime") == {"image": target.runtime_image, "execution_mode": target.execution_mode}
                 and census.get("compiled") is (target.execution_mode == "compiled"),
                 "actual census runtime image/execution disagrees with price target")
        _check_runtime_image_declaration(census, target.runtime_image)
        env = _object(census.get("env"), "census.env")
        _require(env.get("TESSERA_SERVE_MODE") == target.residency, "actual census residency differs from price target")
        capability = _object(census.get("device"), "census.device").get("capability")
        _require(isinstance(capability, list) and len(capability) == 2 and
                 all(type(n) is int and n >= 0 for n in capability) and
                 target.platform == f"sm_{capability[0]}{capability[1]}", "actual census platform differs from price target")
        _require(census.get("verdict") == "served" and census.get("problems") == [], "raw census did not pass its served checks")
        mapping = census.get("declared_name_mapping")
        _require((mapping is None and census.get("declared_names_mapped_to_module_space") is False) or
                 (mapping == {owner: owner for owner in owners} and
                  census.get("declared_names_mapped_to_module_space") is True),
                 "nonidentity or incomplete runtime owner mapping is unsupported; no mapper grammar is guessed")
        records = _object(census.get("records"), "census.records")
        owner_maps = _object(census.get("record_owner"), "census.record_owner")
        _require(set(records) == set(owner_maps) == set(CENSUS_PHASE_REGIMES) and
                 set(table.regimes) == set(CENSUS_PHASE_REGIMES.values()), "census must cover exactly both driven phases/all regimes")
        rank_records = _census_rank_observations(census, tp_degree, target, records)
        limits = pinned_tensor_parallel_limits(table_sha256=table.contract_sha256) if tp_degree > 1 else None
        routes = {}
        for unit, row in units.items():
            facts = lane.unit_structural_facts(unit, row["format"], is_routed_moe=row["context"]["structure"] == "routed_moe",
                role_split=False, in_features=row["columns"], out_features=row["rows"], published_formats=formats)
            operator = row["activation_contract"]
            context = lane.ServingContext(**{**row["context"], "activation_contract": operator})
            # Source member dimensions are not necessarily the fused executed
            # shape. Match endpoint support: do not evaluate such predicates
            # until that projection has one shared, attested home.
            _require(not any(cell.predicates for cell in table.cells
                             if cell.family == facts.payload_family and cell.covers_rung(facts)
                             and lane.cell_matches_serving_context(cell, context)),
                     f"{unit}: executed-unit predicates are unsupported by this receipt projection")
            resolved = lane.resolve_unit_route(facts, table, **target.as_dict(), activation_contract=operator)
            legal, reason = tp_world_admission(row["payload_family"], tp_degree, limits, regimes=resolved.regimes)
            _require(legal, f"{unit}: {reason}")
            _require(all(r.route_status in {lane.ROUTE_STATUS_BACKED, lane.ROUTE_STATUS_BACKED_WITH_SERVE_FLAG}
                         and r.qualification == lane.QUALIFICATION_DEVICE_QUALIFIED for r in resolved.regimes)
                     and len(resolved.regimes) == len(table.regimes), f"{unit}: current contract does not back every required regime")
            routes[unit] = {r.regime: r for r in resolved.regimes}
            row["regime_routes"] = {r.regime: r.as_dict() for r in resolved.regimes}
        served_routes, decoders, n_records = set(), set(), 0
        observations = ((rank, phase, phase_records) for rank, phases in enumerate(rank_records)
                        for phase, phase_records in phases.items())
        for rank, phase, phase_records in observations:
            regime = CENSUS_PHASE_REGIMES[phase]
            seen, replay_owners = set(), {}
            for name, record in _object(phase_records, f"rank {rank} records.{phase}").items():
                _object(record, f"{phase}.{name}")
                candidates = [name] if name in owners else [owner for owner in owners
                    if record.get("kind") == "moe" and name.startswith(owner + ".")]
                _require(len(candidates) == 1 and candidates[0] not in seen,
                         f"{phase}.{name}: extra, duplicate or ambiguous runtime owner")
                owner = candidates[0]
                seen.add(owner)
                replay_owners[name] = owner
                facts = owners[owner]
                structure = facts["structure"]
                kind = "moe" if structure == "routed_moe" else "dense"
                _require(record.get("kind") == kind and record.get("state") == "served" and
                         record.get("policy") == f"{facts['family']}:{target.residency}",
                         f"{phase}.{name}: structure/state/policy differs from written owner")
                if target.execution_mode == "eager":
                    shape = re.fullmatch(r"M([1-9][0-9]*):N([1-9][0-9]*):K([1-9][0-9]*)", str(record.get("shape", "")))
                    _require(shape is not None and (int(shape[1]) == 1) == (regime == "decode"),
                             f"{phase}.{name}: malformed shape or wrong driven regime")
                else:
                    _require(structure == "routed_moe" and str(record.get("shape", "")).startswith("M*:"),
                             f"{phase}.{name}: compiled dense/ambiguous trace agreement unsupported")
                symbol, decoder = record.get("symbol"), record.get("decoder")
                _require(isinstance(symbol, str) and symbol and isinstance(decoder, str) and decoder,
                         f"{phase}.{name}: missing observed launch pair")
                for unit in facts["units"]:
                    route = routes[unit][regime]
                    _require(record.get("contract") == route.activation_contract == units[unit]["activation_contract"],
                             f"{phase}.{name}: activation contract mismatch")
                    _require(any(decoder == expected_decoder and (symbol == expected_symbol or
                                 (structure == "routed_moe" and symbol.startswith(expected_symbol + ":") and
                                  bool(symbol[len(expected_symbol) + 1:])))
                                 for expected_symbol, expected_decoder in route.executes),
                             f"{phase}.{name}: observed launch pair is not declared by its scoped cell")
                    for flag in route.requires_serve_flags:
                        key, _, values = flag.partition("=")
                        _require(env.get(key) in values.split("|"), f"{phase}.{name}: required serve flag {flag} not observed")
                served_routes.add(facts["family"])
                decoders.add(decoder)
                n_records += 1
            _require(seen == set(owners) and (rank != 0 or owner_maps[phase] == replay_owners),
                     f"rank {rank} {phase}: incomplete owner bijection or forged recorded owner map")
        return {"schema": "prismaquant.tessera-scoped-census.v1", "passed": True,
                "checkpoint_identity": identity,
                "target": target.as_dict(), "by_unit": units, "owners": owners,
                "served_routes": sorted(served_routes), "served_decoders": sorted(decoders),
                "n_records": n_records, "contract": table.provenance(),
                "detail": "route census agrees with exact price/artifact/runtime scope in both driven phases"}
    except (TypeError, KeyError, ValueError, OSError, ImportError) as exc:
        if isinstance(exc, TesseraRouteReceiptError):
            raise
        raise TesseraRouteReceiptError(f"malformed scoped route census: {exc}") from exc


__all__ = [
    "TesseraRouteReceiptError",
    "check_route_receipt",
    "parse_route_records",
    "substitute_decoders_from_contract_answer",
]
