"""Explicit A4-only executed-group pricing over immutable qualification evidence.

A v1 policy prices one added routed A4 format, ``FORMAT``. A v2 policy
(PQ #1437) names the added routed A4 formats it prices in ``formats``. The
executed group's maximum belongs to the routed unit, not to the weight
format, so every policy format of a member is priced at the same group scale.
"""
from __future__ import annotations

import argparse
from collections import ChainMap
from collections.abc import Mapping
import copy
import json
import pickle
from pathlib import Path
from .schemas import Contract
from .digests import DIRECT_ASCII_SPACED_LAX, bytes_sha256hex

FORMAT = "TESSERA_E2M1_K2_R896"
SCHEMA = "prismaquant.joint_served_activation_policy.v1"
SCHEMA_V2 = "prismaquant.joint_served_activation_policy.v2"
ROW_TERM_BINDINGS_KEY = "__prismaquant_row_term_bindings_v1__"
FORMAT_MAXIMA_KEY = "__prismaquant_joint_format_maxima_v1__"
_VERIFIED = {}
_GROUP_INDEX = {}


_require = Contract(ValueError, "served activation policy: ").require


def _policy_bytes(bound, label, read_bound):
    if read_bound is None:
        from .stage_inputs import read_bound as _read_bound
        return _read_bound(bound,label)
    raw=read_bound(bound)
    _require(isinstance(raw,(bytes,bytearray)) and bytes_sha256hex(raw)==bound["sha256"],
             "alternate pinned reader changed bound content: "+label)
    return raw


def policy_formats(policy):
    """The added routed A4 formats a v1 or v2 policy prices, in order."""
    if isinstance(policy, dict) and policy.get("schema") == SCHEMA and policy.get("format") == FORMAT:
        return (FORMAT,)
    _require(isinstance(policy, dict) and policy.get("schema") == SCHEMA_V2, "unknown policy scope")
    formats = policy.get("formats")
    _require(isinstance(formats, list) and formats and formats == sorted(set(formats))
             and all(isinstance(fmt, str) for fmt in formats), "unknown policy scope")
    return tuple(formats)


def static_activation_contract_for(fmt, *, structure: str | None = None):
    from .lane_declarations import format_family_for_name
    from .stock_formats import (
        FORMAT_ALIASES, REGISTRY, _refuse_unknown_format,
        canonical_stock_format_name, get_stock_format,
    )

    resolved = canonical_stock_format_name(fmt)
    if resolved in REGISTRY or resolved in FORMAT_ALIASES:
        return get_stock_format(resolved).static_activation_contract
    if resolved.upper() == "FP8_E4M3_BLOCK":
        from .pqx_native_encode import synthesize_pqx_native_format

        return synthesize_pqx_native_format("FP8_E4M3_BLOCK").static_activation_contract
    base, sep, operator = resolved.partition("@")
    upper_base = base.upper()
    family = format_family_for_name(upper_base)
    canonical = f"{upper_base}{sep}{operator}" if family is not None else resolved
    if family is not None:
        if family.id == "exl3":
            from .pqx_rates import parse_exl3_format_name
            parse_exl3_format_name(canonical)
            return None
        if family.id == "urtq1":  # fp16_unquantized: a valid URTQ1 name has no static activation scale.
            from .urtq_names import parse_urtq_format_name
            parse_urtq_format_name(canonical)
            return None
        if family.id != "tessera":
            raise KeyError(
                f"Unsupported format family {family.id!r} for served activation contract: {fmt!r}"
            )
        from .tessera_render import synthesize_tessera_spec

        spec = synthesize_tessera_spec(canonical, structure=structure)
        if spec is not None:
            return spec.static_activation_contract
    _refuse_unknown_format(fmt, canonical)


def derive_policy(original_prepared, *, formats=None, read_bound=None):
    """Derive the existing runtime's scale reduction from authenticated full draw.

    With ``formats`` unset, the v1 policy for ``FORMAT``. With ``formats``, a
    v2 policy over those added formats, each of which must quantize its input
    to 4 bits.
    """
    from .stage_inputs import read_bound as _read_bound
    from .cost_stage_checkpoint import canonical_json_sha256
    from .model_profiles import detect_profile
    from .nvfp4_activation_contract import routed_executed_max_abs, LEGACY_INPUT_GLOBAL_SCALE_POLICY
    prepared = json.loads(_policy_bytes(original_prepared, "served-group original prepared", read_bound))
    _require(prepared.get("status") == "complete" and prepared["calibration_input"]["shape"] == [512, 512],
             "requires the original complete 512x512 qualification")
    cache = pickle.loads(_policy_bytes(prepared["production_cache"], "served-group original PWC", read_bound))
    census_binding = cache.metadata["inputs"]["census"]
    census = json.loads(_policy_bytes(census_binding, "served-group source census", read_bound))
    _require(set(census["unit_shapes"]) == set(prepared["formats_by_qname"]), "source roster differs")
    maxima = cache.activation_max_abs
    effective, declaration = routed_executed_max_abs(
        maxima, profile=detect_profile(census["model"]),
        expected_members=prepared["formats_by_qname"], policy=LEGACY_INPUT_GLOBAL_SCALE_POLICY)
    _require(declaration is not None and declaration["roster_complete"], "requires complete routed groups")
    members = {name for row in declaration["groups"].values() for name in row["members"]}
    if formats is None:
        scope = {"schema": SCHEMA, "format": FORMAT}
    else:
        formats = list(formats)
        _require(formats and formats == sorted(set(formats)), "policy formats must be a sorted unique list")
        for fmt in formats:
            _require(static_activation_contract_for(fmt) is not None,
                     f"policy may only price A4 formats; {fmt} is not A4")
        scope = {"schema": SCHEMA_V2, "formats": formats}
    # Only newly added routed A4 candidates change pricing semantics. Existing
    # dense A4 and every original candidate retain their exact old activation.
    _require(all(fmt not in prepared["formats_by_qname"][name]
                 for name in members for fmt in policy_formats(scope)),
             "policy may only price newly added routed A4 candidates")
    result = {**scope, "original_prepared": dict(original_prepared),
        "original_cache": dict(prepared["production_cache"]), "census": dict(census_binding),
        "source_model_identity_sha256": canonical_json_sha256(prepared["source_model_identity"], where="served-group source"),
        "calibration_input": copy.deepcopy(prepared["calibration_input"]),
        "qualification_max_abs": {name: maxima[name] for name in sorted(members)},
        "effective_max_abs": {name: effective[name] for name in sorted(members)},
        "executed_grouping": declaration,
        "semantics": "new_joint_A4_prices_use_executed_group_scales; original_qualification_unchanged"}
    return result


def verify_policy(bound, *, original_prepared=None, read_bound=None):
    from .stage_inputs import bound_stat_fence as _bound_stat_fence, read_bound as _read_bound
    key = (bound["path"], bound["sha256"], _bound_stat_fence(Path(bound["path"])))
    cached = _VERIFIED.get(key)
    if cached is not None and cached["fences"] == tuple(
            (b["path"], b["sha256"], _bound_stat_fence(Path(b["path"]))) for b in cached["dependencies"]):
        policy = cached["policy"]
    else:
        policy = json.loads(_policy_bytes(bound, "served activation policy", read_bound))
        formats = policy_formats(policy)
        dependencies = [dict(bound)] + [policy[k] for k in ("original_prepared", "original_cache", "census")]
        before = tuple((b["path"], b["sha256"], _bound_stat_fence(Path(b["path"]))) for b in dependencies)
        _require(before[0] == key, "policy changed while it was read")
        _require(policy == derive_policy(policy["original_prepared"],
                                         **({} if policy["schema"] == SCHEMA else {"formats": formats}),
                                         **({} if read_bound is None else {"read_bound":read_bound})),
                 "group maxima or calibrated source evidence changed")
        _require(before == tuple((b["path"], b["sha256"], _bound_stat_fence(Path(b["path"])))
                                 for b in dependencies), "calibrated policy inputs changed during verification")
        _VERIFIED.clear()
        _VERIFIED[key] = {"policy": policy, "dependencies": dependencies,
            "fences": before}
    if original_prepared is not None:
        _require(policy["original_prepared"] == original_prepared, "original prepared binding differs")
    return policy


def pricing_formats(roster, selections=None):
    """Resolve explicit operator choices over the qualified weight formats."""
    if selections is None:
        return roster
    from .activation_operators import candidate_format

    _require(isinstance(selections, dict) and selections, "activation_candidates must be a nonempty object")
    available = {fmt for formats in roster.values() for fmt in formats}
    for fmt, choices in selections.items():
        _require(fmt in available and fmt.startswith("TESSERA_") and "@" not in fmt,
                 f"activation_candidates names an unqualified weight format {fmt!r}")
        _require(isinstance(choices, list) and choices and all(isinstance(choice, str) for choice in choices)
                 and len(set(choices)) == len(choices), f"{fmt}: expected distinct activation_contract choices")
    return {name: tuple(candidate_format(fmt, operator) if operator is not None else fmt
                        for fmt in formats for operator in selections.get(fmt, (None,)))
            for name, formats in roster.items()}


def format_activation_maxima(maxima, spec):
    """Resolve an explicitly format-scoped transient view; never mutate maxima."""
    overrides = (maxima or {}).get(FORMAT_MAXIMA_KEY, {})
    if not overrides:
        return maxima
    selected = overrides.get(spec.name)
    if selected is None:
        return maxima
    _require(getattr(spec, "act_bits", None) == 4, "only a declared A4 format can override activation maxima")
    return ChainMap(selected, maxima)


def activate_policy(cache, bound):
    """Attach pricing-only policy; leave persisted maxima and all receipts intact."""
    return _attach_policy(cache, bound, verify_policy(bound))


def activate_verified_policy(cache, bound, policy):
    """Attach a policy whose derivation was verified once, at prepare.

    The Stage B head slice (PQ #1010) re-derives the policy in the metadata
    producer and binds its file by digest; the quantum passes the bytes it
    read against that digest. The scope and every cache-facing check below
    still run here; only the campaign-wide re-derivation does not repeat.
    """
    policy_formats(policy)
    return _attach_policy(cache, bound, policy)


def _attach_policy(cache, bound, policy):
    from .nvfp4_activation_contract import resolve_input_global_scale_policy
    _require(resolve_input_global_scale_policy() == policy["executed_grouping"]["input_global_scale_policy"],
             "active scale arithmetic differs from the explicit policy")
    formats = policy_formats(policy)
    for name, maximum in policy["qualification_max_abs"].items():
        _require(cache.activation_max_abs.get(name) == maximum, "cache qualified maximum differs for " + name)
        for fmt in formats:
            _require((name, fmt) in cache.weights, f"new A4 candidate missing for {name}: {fmt}")
    cache._joint_served_activation = (dict(bound), policy)
    cache._joint_activation_maxima_view = {
        **cache.activation_max_abs,
        FORMAT_MAXIMA_KEY: {fmt: policy["effective_max_abs"] for fmt in formats}}
    return policy


def row_term_bindings(formats_by_qname, scopes):
    """Replay the declared serving scopes against the exact pinned probe bytes."""
    from .activation_operators import candidate_activation

    operators = {operator for formats in formats_by_qname.values() for fmt in formats
                 if (operator := candidate_activation(fmt)) is not None}
    if not operators:
        return {}
    from .tessera_runtime_contract import (
        packaged_activation_quantizers, require_activation_quantizer_attested,
    )

    _require(isinstance(scopes, dict) and operators <= scopes.keys(),
             "T2 pricing requires row_term_scopes for the selected activation operators")
    digest, table = packaged_activation_quantizers()
    result = {}
    for operator in sorted(operators):
        scope = scopes[operator]
        _require(isinstance(scope, dict) and set(scope) == {"platform", "executing_image", "kernel_build"}
                 and isinstance(scope["platform"], str)
                 and (scope["executing_image"] is None or isinstance(scope["executing_image"], str))
                 and isinstance(scope["kernel_build"], str),
                 f"{operator}: row term scope requires platform, executing_image and kernel_build")
        stamp = require_activation_quantizer_attested(
            operator, table=table, contract_sha256=digest, **scope)
        _require(stamp["attests"] == ["row_terms_v1"], f"{operator}: requires row_terms_v1 proof")
        result[operator] = {field: stamp[field] for field in
                            ("activation_contract", "platform", "backend", "op", "kernel_build", "contract_sha256")}
        result[operator].update(image=stamp["generated"]["image"],
                                scope="bare_metal" if stamp["generated"]["image"] is None else "container")
    return result


def require_row_term_binding(fmt, binding):
    """Check the recorded identity against the runtime's verified row terms."""
    from .activation_operators import candidate_activation

    operator = candidate_activation(fmt)
    _require(isinstance(binding, dict) and binding.get("activation_contract") == operator,
             "missing row_terms_v1 activation provenance")
    try:
        scope = dict(platform=binding["platform"], executing_image=binding["image"],
                     kernel_build=binding["kernel_build"])
        expected = row_term_bindings({"unit": (fmt,)}, {operator: scope})
    except (KeyError, RuntimeError, ValueError) as exc:
        raise ValueError(f"row_terms_v1 activation provenance: {exc}") from exc
    _require(binding == expected[operator], "row_terms_v1 activation provenance differs")


def joint_activation_maxima(cache):
    active = getattr(cache, "_joint_served_activation", None)
    maxima = (getattr(cache, "activation_max_abs", None) if active is None
              else cache._joint_activation_maxima_view)
    bindings = getattr(cache, "_joint_row_term_bindings", None)
    return ChainMap({ROW_TERM_BINDINGS_KEY: bindings}, maxima or {}) if bindings else maxima


def policy_group(policy, name, fmt):
    if fmt not in policy_formats(policy) or name not in policy["effective_max_abs"]:
        return None
    cached = _GROUP_INDEX.get(id(policy))
    if cached is None or cached[0] is not policy:
        index = {member: (key, group) for key, group in policy["executed_grouping"]["groups"].items()
                 for member in group["members"]}
        _GROUP_INDEX.clear()
        _GROUP_INDEX[id(policy)] = (policy, index)
    return _GROUP_INDEX[id(policy)][1][name]


def operator_policy_record(bound, policy, name, fmt, qualification_activation):
    group = policy_group(policy, name, fmt)
    if group is None:
        return None
    return {"schema": SCHEMA, "policy": dict(bound), "group": group[0],
            "qualification_activation": copy.deepcopy(qualification_activation)}


def require_priced_activation(bound, policy, name, fmt, qualification_activation, operator):
    """The sole exception to old qualification==priced-activation equality."""
    group = policy_group(policy, name, fmt)
    if group is None:
        _require(operator.get("served_activation_policy") is None, "unscoped activation override")
        _require(operator["activation"] == qualification_activation, "original activation changed")
        return None
    expected = copy.deepcopy(qualification_activation)
    _require(expected["act_bits"] == 4 and expected["static_contract"]["measured_as_served"] is True,
             "qualification is not the served static A4 contract")
    _require(expected["activation_max_abs"] == policy["qualification_max_abs"][name],
             "qualified activation maximum differs")
    expected["activation_max_abs"] = group[1]["max_abs"]
    expected["input_global_scale"] = group[1]["input_global_scale"]
    _require(operator["activation"] == expected, "priced activation differs from the executed group")
    _require(operator.get("served_activation_policy") == operator_policy_record(
        bound, policy, name, fmt, qualification_activation), "operator policy/qualification binding differs")
    return group[1]["input_global_scale"]


PRICED_STATIC_SCALES_SCHEMA = "prismaquant.tessera_activation_static_scales.v1"


def priced_static_scales(assignment: "Mapping[str, str]",
                         costs: "Mapping", *, policy, served_activation_policy=None) -> dict:
    """The static A-side scale VALUE each selected Tessera unit was priced under.

    ``{"schema": PRICED_STATIC_SCALES_SCHEMA, "units": {unit: scale},
    "input_global_scale_policy": policy}`` for every unit the assignment gives
    a Tessera format whose cost row carries ``input_global_scale`` (the
    campaign stamps it on every row whose route executes the static NVFP4
    contract, measured and interpolated alike).
    Empty ``units`` when no selected row carries one -- still a claim, and a
    different one from the block being absent.

    ``policy`` is the FORMULA those values came out of, and it is an argument
    rather than a live resolution on purpose: the value is a function of the
    policy (``6/amax`` under ``legacy_6_over_calibration_amax.v1``, ``448*6/
    amax`` under ``full_e4m3_range_448x6_over_calibration_amax.v1``), so an
    allocator that read its own environment could stamp one label on the other
    policy's numbers.  The caller passes the cost table's own
    ``provenance.activation_static_scales.policy`` -- what actually priced the
    rows -- and a table that carries none is refused rather than defaulted
    (RobTand/prismaquant#624).

    The allocator stamps this beside ``tessera_hessian`` in the layer_config
    metadata; the export gate (``tessera_export_lane.
    require_priced_export_inputs``) reads the file the exporter is handed
    and refuses a W4A4 unit whose served scalar is not the value here
    (RobTand/prismaquant#204).  Until then the gate checked only that the
    unit's key existed in the file, so a file carrying 1.0 and one carrying
    10000.0 at the same key were both "the priced scales".

    A selected W4A4 unit whose row carries no scale is deliberately left
    out rather than given a default: the gate refuses it by name as unbound,
    which is the honest answer for a row that never said what priced it.
    """
    from .tessera_formats import parse_tessera_format_name
    from .nvfp4_activation_contract import (
        resolve_input_global_scale_policy, routed_static_scale_grouping,
    )

    from .activation_operators import candidate_activation, requires_input_global_scale

    units: dict[str, float] = {}
    for name, fmt in sorted((assignment or {}).items()):
        fmt = str(fmt)
        if parse_tessera_format_name(fmt) is None:
            continue
        operator = candidate_activation(fmt)
        if operator is not None and not requires_input_global_scale(operator):
            continue
        rows = (costs or {}).get(name)
        row = rows.get(fmt) if isinstance(rows, Mapping) else None
        scale = row.get("input_global_scale") if isinstance(row, Mapping) \
            else None
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            continue
        units[name] = float(scale)
    block = {"schema": PRICED_STATIC_SCALES_SCHEMA, "units": units}
    # Named only when there IS a priced scalar to name a formula for.  A
    # selection that priced none (every route dynamic, or a static row that
    # never said what priced it) has no policy to declare, and the export gate
    # refuses that unit as unbound before it ever asks for one.
    if units:
        if policy is None:
            raise ValueError(
                "the cost table carries no activation_static_scales.policy, "
                "so the input_global_scale formula its rows were priced under "
                "is unknown; the export gate would then stamp an unbound "
                "policy onto the ship record. Re-run the campaign, whose "
                "provenance names it (RobTand/prismaquant#624).")
        block["input_global_scale_policy"] = (
            resolve_input_global_scale_policy(policy))
    # A selection with per-expert routed static scales declares the grouping
    # they were priced under -- per_unit.v1, the only one the campaign prices --
    # so the export gate reads an answer rather than an absence (#624).  Derived
    # from the units the rows priced, not from a caller argument.
    grouping = routed_static_scale_grouping(units)
    if served_activation_policy is not None:
        served = verify_policy(served_activation_policy)
        affected = []
        for name, fmt in assignment.items():
            group = policy_group(served, name, fmt)
            if group is None:
                continue
            row = costs[name][fmt]
            operator = row['joint_operator_identity']
            qualified = operator.get('served_activation_policy', {}).get('qualification_activation')
            if not isinstance(qualified, Mapping):
                raise ValueError(f'{name}: executed-group price lacks its original qualification activation')
            scale = require_priced_activation(served_activation_policy, served, name, fmt, qualified, operator)
            if units.get(name) != scale:
                raise ValueError(f'{name}: priced static scale differs from executed-group operator')
            affected.append(name)
        if affected:
            grouping = copy.deepcopy(served['executed_grouping'])
            block['served_activation_policy'] = dict(served_activation_policy)
    if grouping is not None:
        block["activation_scale_grouping"] = grouping
    return block


def bind_joint_served_quantizer(formats_by_qname, *, context="joint Stage B activation pricing", structure_by_qname=None):
    """Require the actual served static-A4 operator before activation pricing.

    A registered binding includes the inspected image and extension build.
    A missing operator refuses; the Torch arithmetic model is never a price.
    A16/dynamic-only rosters do not load the serving extension.

    This is the one owner of the rule. Stage B calls it, and so does the
    Stage A campaign seam (``tessera_cell_measurement._bind_served_quantizer``,
    RobTand/prismaquant#1481), naming its own ``context``.
    """
    from .nvfp4_activation_contract import _served_nvfp4_act_qdq_enabled, bind_served_quantizer_identity

    served_override = _served_nvfp4_act_qdq_enabled()
    structures = structure_by_qname or {}
    candidates = {(fmt, structures.get(name)) for name, formats in formats_by_qname.items() for fmt in formats}
    for fmt, structure in sorted(candidates, key=lambda pair: (pair[0], pair[1] or "")):
        contract = static_activation_contract_for(fmt, structure=structure)
        if contract is not None and (contract.measured_as_served or served_override):
            identity = bind_served_quantizer_identity(require=True, context=context)
            if contract.served_quantizer is not None and contract.served_quantizer != identity:
                raise RuntimeError(f"{context}: format overrides the served quantizer binding")
            return identity.as_record()
    return None


def main(argv=None):
    from .cost_stage_checkpoint import publish_new_bytes
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-prepared", required=True)
    parser.add_argument("--original-prepared-sha256", required=True)
    parser.add_argument("--format", action="append", dest="formats",
                        help="an added routed A4 format to price (repeatable); unset writes the v1 policy for "
                             + FORMAT)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = derive_policy({"path": args.original_prepared, "sha256": args.original_prepared_sha256},
                           formats=None if args.formats is None else sorted(set(args.formats)))
    raw = DIRECT_ASCII_SPACED_LAX.encoded(result) + b"\n"
    _require(publish_new_bytes(Path(args.out), raw), "output already exists")
    print(json.dumps({"status": "proposed", "path": args.out,
                      "members": len(result["effective_max_abs"]),
                      "groups": len(result["executed_grouping"]["groups"])}))


if __name__ == "__main__":
    main()
