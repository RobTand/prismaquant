"""Bind measured B2, isolated latency, resident storage and actual wire frames to one schedule."""
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from math import isfinite

from .digests import DIRECT_ASCII_STRICT as codec, is_sha256hex
from .pact_campaign_io import (
    GATE_ESTIMATOR, wire_health, campaign_experts, cell_attests_launch, read_pin, recorded_wave2c, require, sensitivity_shards_digest, write,
)
from .pact_campaign_mixed import pqx_block_options
from .pact_routed_tiered_dp import DEFAULT_ROUTING_PRIOR_BETA, pooled_objective
from .pqx_runtime import pricing_scope
from .pact_campaign_roles import EMBEDDING_OWNERS, modeled_roles_digest
from .pact_checkpoint_files import frame_identity, frame_price_identity
from .pact_campaign_plan import format_entry


def priced_frame_identities(priced, modules):
    identities = {}
    for name, info in modules.items():
        frame = priced["frames"][f"{info['format']}/{name}"]
        if "reference_operators" in frame:
            require(info["container_bytes"] == frame["container_bytes"]
                    and modeled_roles_digest(info["roles"]) == frame["roles_sha256"],
                    f"served modeled frame differs at {name}")
        identities[name] = frame_price_identity(frame)
    return identities


def bind_static_costs(info, units, costs, scale_ref, scales, *, assignment=None):
    if scales is None:
        return
    served = ([scales[role["group"]] for role in info["source_roles"]] if "source_layout" in info
              else [scales["dense"]] * len(units))
    for unit, scale in zip(units, served, strict=True):
        cell = costs[unit][assignment[unit] if assignment is not None else info["format"]]
        require(scale_ref and cell.get("input_scales_sha256") == scale_ref["sha256"]
                and isfinite(scale) and scale > 0 and cell.get("input_global_scale") == scale,
                f"B2 activation scale differs from catalog or served export at {unit}")


def _trace_pair(record):
    pair = []
    for key in ("fit_trace", "gate_trace"):
        values = []
        if key in record:
            ref = record[key]
            values.append(ref.get("sha256") if isinstance(ref, dict) else getattr(ref, "sha256", ref))
        if key + "_sha256" in record:
            values.append(record[key + "_sha256"])
        if values:
            require(all(is_sha256hex(v) and v == values[0] for v in values), f"invalid {key} binding")
            pair.append(values[0])
    require(len(pair) in (0, 2), "fit and gate trace bindings must occur together")
    return tuple(pair)


def require_price_traces(record, receipt):
    require(_trace_pair(record) == _trace_pair(receipt.evidence), "Stage 1 traces differ from Stage 2")


def _cost_table_with_policy(spec, base, receipt, *, replay_recipe=None, plan=None):
    from .pact_continuous_surface import (measurement_protocol, observation_lower, require_b2_measurement,
                                          require_one_weight_delta)
    from .activation_operators import grid_activation_contract, requires_input_global_scale
    historical = recorded_wave2c(replay_recipe) and spec == (replay_recipe["price"] | {
        k: replay_recipe[k] for k in ("scope", "receipt")})
    costs = defaultdict(dict)
    escapes = {}
    protocol = quantizer = None
    contracts = {}
    for ref in spec["sensitivity"]:
        doc = read_pin(base, ref)
        require_price_traces(doc, receipt)
        require(doc.get("plan_inputs_sha256") == receipt.scope.profile_sha256 or historical and "plan_inputs_sha256" not in doc,
                "B2 teacher plan differs from Stage 2")
        require(doc["weights_sha256"] == receipt.scope.checkpoint_sha256
                and doc["routing_traces_sha256"] == receipt.scope.routing_trace_sha256
                and doc["fit_ids_sha256"] == receipt.evidence["fit_ids"].sha256, "B2 calibration scope differs")
        if "sequence_batch" in doc:
            current_batch = doc["sequence_batch"]
            require(type(current_batch) is int and current_batch >= 1
                    and (plan is None or current_batch < campaign_experts(plan)[1]), "invalid B2 sequence_batch")
        else:
            current_batch = None
        if "decode_always_a16" in doc:
            current_decode_a16 = doc["decode_always_a16"]
            require(current_decode_a16 is True, "invalid B2 decode_always_a16")
        else:
            current_decode_a16 = False
        if "decode_always_a16" in spec:
            require(type(spec["decode_always_a16"]) is bool and current_decode_a16 == spec["decode_always_a16"],
                    "B2 decode_always_a16 differs from spec")
        current = (measurement_protocol(doc), current_batch, current_decode_a16)
        require(protocol in (None, current), "B2 components used different probes")
        require_one_weight_delta(contracts, doc, "B2 components used different probes",
                                 gate_estimator=None if historical else GATE_ESTIMATOR)
        protocol = current
        if not historical:
            formats = {fmt for name, choices in doc["per_unit"].items() if name not in EMBEDDING_OWNERS for fmt in choices}
            if any(requires_input_global_scale(grid_activation_contract(entry["grid"], entry.get("activation_contract")))
                   for entry in map(format_entry, formats)):
                from .nvfp4_activation_contract import ServedQuantizerIdentity
                registered = ServedQuantizerIdentity.from_registered_record(doc.get("served_quantizer"))
                require(quantizer in (None, registered), "B2 shards used different served quantizers")
                quantizer = registered
        for unit, formats in doc["per_unit"].items():
            require(not costs[unit].keys() & formats.keys(), f"duplicate B2 prices for {unit}")
            for fmt, row in formats.items():
                if msg := wire_health(row):
                    escapes.setdefault(unit, {})[fmt] = msg
                if "adaptive" in (spec.get("continuous") or {}) and "b2_lower_bound" in row:
                    observation_lower(row)
                    continue
                require_b2_measurement(row)
                value = row["b2"]
                require(type(value) in (int, float) and isfinite(value) and value >= 0, f"invalid B2 at {unit}/{fmt}")
            costs[unit].update(formats)
    return costs, bool(protocol is not None and protocol[2]), escapes


def cost_table(spec, base, receipt, *, replay_recipe=None, plan=None):
    return _cost_table_with_policy(spec, base, receipt, replay_recipe=replay_recipe, plan=plan)[0]


def subset_priced_schedule(schedule, allowed, *, fixed_formats=()):
    require(isinstance(allowed, list) and allowed and all(isinstance(fmt, str) for fmt in allowed),
            "allowed_formats requires a non-empty list of strings")
    allowed_set = set(allowed)
    require(len(allowed_set) == len(allowed), "allowed_formats requires unique strings")
    menus = schedule["blocks"]
    universe = {fmt for menu in menus for option in menu for fmt in option["assignment"].values()}
    escaped = {fmt for row in schedule.get("wire_health_escapes", {}).values() for fmt in row}
    unknown = allowed_set - universe - set(fixed_formats) - escaped
    require(not unknown, f"unknown allowed_formats: {sorted(unknown)}")
    blocks = [[option for option in menu if allowed_set.issuperset(option["assignment"].values())] for menu in menus]
    for menu, subset in zip(menus, blocks, strict=True):
        require(subset, f"no allowed candidate for block {sorted(menu[0]['assignment'])}")
    return schedule | {"blocks": blocks}


def captured_price_check(checks, table, scope, key, phase, q, rec, image, m, fmt=None):
    op = scope.operators[key]
    match = checks[key][phase][fmt or op.candidate(q)]
    pair = rec["symbol"], rec["decoder"]
    require(tuple(match["raw_launch"]) == pair and match["platform"] == rec["platform"]
            and match["agreement"]["runtime"]["image"] == image
            and match["agreement"]["runtime"]["activation_contract"] == op.activation_contract
            and cell_attests_launch(table, scope, op, pair, rec["platform"], m, image, rung=q),
            "captured price check differs from qualified launch")
    return match


class UnrecordedPriceChecks(ValueError):
    """An archived census needs the dispatch and scale readers from its serving image."""


def price_tp_degree(plan, scope, protocol):
    """Bind the plan's world ranks to the Stage 2 storage owners and return the TP degree.

    The receipt counts storage owners: the TP x EP world ranks. Expert parallel ranks hold whole experts,
    so only the TP degree slices a tensor.
    """
    degree, tp, ep = scope.tensor_parallel, plan["tensor_parallel"], plan.get("expert_parallel", 1)
    # As pact_campaign_report._receipt_degree: a dense operator fixture has no routed workers.
    fixture = not plan.get("stacks") and scope.checkpoint_kind == "operator_fixture" and scope.structure == "dense"
    require(degree == (tp if fixture else tp * ep), "price inputs differ from the receipt rank count")
    # A TP-only receipt may omit parallelism. Any supplied dimensions must agree with the plan.
    parallel = protocol.get("parallelism")
    require((parallel is None and degree == tp or codec.encoded({k: (parallel or {}).get(k) for k in (
                "tp_size", "ep_size", "world_size")}) == codec.encoded(dict(tp_size=tp, ep_size=ep, world_size=degree)))
            and tuple(scope.rank_ownership) == tuple(f"rank{r}" for r in range(degree)),
            "price parallelism differs from Stage 2")
    return tp


def _census_backings(census, rank):
    """Keep only the tensor identities and sizes after pricing each census."""
    labels = census["operators"].keys() | {f"rank{rank}/stock" if rank else "stock"}
    total, backings = census["resident_cuda_bytes"], census.get("backings")
    require(isinstance(backings, list) and backings, "missing Stage 2 census backings")
    seen, rows = set(), []
    for row in backings:
        require(isinstance(row, dict) and type(row.get("rank")) is int and row["rank"] == rank
                and type(row.get("byte_count")) is int and row["byte_count"] > 0
                and isinstance(row.get("owners"), list) and row["owners"], "invalid census backing")
        owners = []
        for owner in row["owners"]:
            require(isinstance(owner, dict), "invalid census owner")
            key = tuple(owner.get(k) for k in ("operator", "module", "tensor"))
            require(all(isinstance(k, str) and k for k in key) and key not in seen, "invalid or duplicate census owner")
            seen.add(key)
            owners.append(key)
        rows.append((row["byte_count"], tuple(sorted(owners))))
    require({key[0] for key in seen} == labels, "resident operators differ from census")
    require(type(total) is int and sum(size for size, _ in rows) == total, "census backing total differs")
    return labels, sorted(rows)


def _check_resident_inventory(receipt, censuses):
    """Rebuild shared storage by owner. Local backing IDs do not persist across arms."""
    expected = []
    for rank, arms in enumerate(censuses):
        groups = {}
        for _, rows in arms.values():
            for size, owners in rows:
                merged = set(owners)
                for key in owners:
                    if key in groups:
                        previous, aliases = groups[key]
                        require(previous == size, f"resident backing size differs across arms for {key}")
                        merged.update(aliases)
                groups.update(dict.fromkeys(merged, (size, frozenset(merged))))
        combined = sorted((size, tuple(sorted(group))) for size, group in set(groups.values()))
        for arm, (labels, rows) in arms.items():
            projected = ((size, tuple(key for key in group if key[0] in labels)) for size, group in combined)
            require(sorted(row for row in projected if row[1]) == rows, f"resident backing projection differs for {arm}")
        expected.extend((rank, f"census-{i:05d}", size, group) for i, (size, group) in enumerate(combined))
    actual = [(row.rank, row.backing, row.byte_count, tuple((o.operator, o.module, o.tensor) for o in row.owners))
              for row in receipt.resident_inventory]
    require(actual == expected and {o.operator for row in receipt.resident_inventory for o in row.owners}
            == receipt.scope.operators.keys(), "resident inventory differs from Stage 2 rank censuses")


def slowest_rank_isolated(rank_trials, phases):
    """As Stage 2: the mean over reps and sides of the slowest rank's isolated draw for each module."""
    from statistics import mean

    isolated = {}
    for phase in phases:
        draws = list(zip(*([row for row in rows if row["phase"] == phase] for rows in rank_trials), strict=True))
        isolated[phase] = {m: mean(max(row[side]["isolated"][m] for row in draw) for draw in draws for side in "AB")
                           for m in draws[0][0]["order"]}
    return isolated


def allowed_decoder_rates(allowed_formats, family, contract):
    """Collect decoder rates for one family and operator."""
    from .pact_campaign_roles import format_lane
    from .urtq_spec import FAMILY as URTQ_FAMILY
    from .exl3_lane import EXTENDED_FAMILY, FAMILY
    prefix = {FAMILY: "EXL3_", EXTENDED_FAMILY: "EXL3_EXT_", URTQ_FAMILY: "URTQ1_"}.get(family, "PQ_")
    return {rate for f in allowed_formats if f.startswith(prefix) and not (family == FAMILY and f.startswith("EXL3_EXT_"))
            for owner, activation, rate in [format_lane(f)] if (owner, activation) == (family, contract)}


_ROUTING_EVIDENCE_KEYS = frozenset({"schema", "evidence_kind", "unit_exposure", "stacks"})
_ROUTING_STACK_EVIDENCE_KEYS = frozenset({
    "projections", "experts", "spans", "span_weights", "span_exposure", "cells", "span_cell_b2",
})
_FORBIDDEN_RAW_ROW_PRIOR_KEYS = ("zero_visit_prior", "routing_prior")


def _validate_doc_routing_evidence(doc, doc_routed_names, units=None):
    """Validate one sensitivity document's ``routing_evidence`` against its per-unit visits and draw metadata."""
    from .pact_routed_tiered_dp import ROUTING_EVIDENCE_KIND, ROUTING_EVIDENCE_SCHEMA
    from .pqx_spec import resolve_moe_expert_role

    ev = doc["routing_evidence"]
    require(isinstance(ev, dict) and set(ev.keys()) == _ROUTING_EVIDENCE_KEYS,
            "invalid routing_evidence fields")
    require(ev["schema"] == ROUTING_EVIDENCE_SCHEMA,
            f"unsupported routing_evidence schema {ev['schema']!r}")
    require(ev["evidence_kind"] == ROUTING_EVIDENCE_KIND,
            f"unsupported routing_evidence evidence_kind {ev['evidence_kind']!r}")
    require(isinstance(ev["unit_exposure"], dict) and isinstance(ev["stacks"], dict),
            "routing_evidence unit_exposure and stacks must be dicts")
    require(set(ev["unit_exposure"].keys()) == set(doc_routed_names),
            "routing_evidence.unit_exposure does not match the document's routed_moe units")
    doc_stacks = set()
    for unit in doc_routed_names:
        role = resolve_moe_expert_role(unit, units[unit] if units is not None else None)
        require(role is not None, f"{unit}: routed_moe unit cannot resolve MoE expert role")
        doc_stacks.add(role[0])
    require(set(ev["stacks"].keys()) <= doc_stacks,
            "routing_evidence.stacks names stacks absent from this document")

    swg = doc.get("sequences_with_gradient")
    require(isinstance(swg, dict),
            "sensitivity document with routing_evidence requires sequences_with_gradient")
    for unit in sorted(doc_routed_names):
        count = ev["unit_exposure"][unit]
        require(type(count) is int and count >= 0,
                f"invalid routing_evidence.unit_exposure at {unit!r}")
        require(unit in swg and type(swg[unit]) is int and swg[unit] >= 0 and swg[unit] == count,
                f"{unit}: routing_evidence.unit_exposure ({count}) disagrees with sequences_with_gradient ({swg.get(unit)!r})")

    total_seqs = doc.get("total_seqs")
    completion_tokens = doc.get("completion_tokens")
    require(type(total_seqs) is int and total_seqs > 0,
            "sensitivity document with routing_evidence requires positive integer total_seqs")
    require(type(completion_tokens) is int and completion_tokens > 0,
            "sensitivity document with routing_evidence requires positive integer completion_tokens")
    k_probes, seq_len = doc.get("k_probes"), doc.get("seq_len")
    if k_probes is not None or seq_len is not None:
        require(type(k_probes) is int and k_probes > 0 and type(seq_len) is int and seq_len > 0,
                "invalid k_probes or seq_len in sensitivity document")
        per_proj_row_cap = k_probes * seq_len
    else:
        per_proj_row_cap = None

    for stack, srec in ev["stacks"].items():
        require(isinstance(stack, str) and isinstance(srec, dict) and set(srec.keys()) == _ROUTING_STACK_EVIDENCE_KEYS,
                f"{stack}: invalid routing_evidence stack fields")
        spans = srec["spans"]
        span_weights = srec["span_weights"]
        require(isinstance(spans, list) and len(spans) >= 2
                and all(isinstance(s, list) and len(s) == 2 and all(type(x) is int for x in s) and 0 <= s[0] < s[1] for s in spans)
                and spans[0][0] == 0
                and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
                and spans[-1][1] == total_seqs,
                f"{stack}: routing_evidence spans must contiguously cover [0, {total_seqs}) in at least two spans")
        require(isinstance(span_weights, list) and len(span_weights) == len(spans)
                and all(type(w) is int and w > 0 for w in span_weights)
                and sum(span_weights) == completion_tokens,
                f"{stack}: routing_evidence span_weights must be positive ints summing to completion_tokens ({completion_tokens})")
        projs = srec["projections"]
        experts_list = srec["experts"]
        require(isinstance(projs, list) and bool(projs) and all(isinstance(p, str) and bool(p) for p in projs)
                and len(set(projs)) == len(projs),
                f"{stack}: invalid routing_evidence projections")
        require(isinstance(experts_list, list) and len(experts_list) >= 2
                and all(type(e) is int and e >= 0 for e in experts_list)
                and len(set(experts_list)) == len(experts_list),
                f"{stack}: invalid routing_evidence experts")
        exp_mat = srec["span_exposure"]
        require(isinstance(exp_mat, list) and len(exp_mat) == len(projs)
                and all(isinstance(p_rows, list) and len(p_rows) == len(spans)
                        and all(isinstance(row, list) and len(row) == len(experts_list)
                                and all(type(x) is int and x >= 0 for x in row) for row in p_rows)
                        for p_rows in exp_mat),
                f"{stack}: routing_evidence span_exposure must be a P x R x E matrix of non-negative ints")
        if per_proj_row_cap is not None:
            for pi, p_rows in enumerate(exp_mat):
                for r, row in enumerate(p_rows):
                    cap = per_proj_row_cap * (spans[r][1] - spans[r][0])
                    require(all(x <= cap for x in row),
                            f"{stack}.{projs[pi]} span {spans[r]}: span_exposure exceeds draw cap {cap}")
        cells = srec["cells"]
        require(isinstance(cells, list) and bool(cells)
                and all(isinstance(c, list) and len(c) == 2 and c[0] in projs
                        and isinstance(c[1], str) and bool(c[1]) and c[1] != "BF16" for c in cells)
                and len({tuple(c) for c in cells}) == len(cells),
                f"{stack}: routing_evidence cells must be a non-empty list of unique [projection, format] pairs")
        span_cell_b2 = srec["span_cell_b2"]
        require(isinstance(span_cell_b2, list) and len(span_cell_b2) == len(cells)
                and all(isinstance(c_rows, list) and len(c_rows) == len(spans)
                        and all(isinstance(row, list) and len(row) == len(experts_list)
                                and all(type(x) in (int, float) and isfinite(x) and x >= 0.0 for x in row) for row in c_rows)
                        for c_rows in span_cell_b2),
                f"{stack}: routing_evidence span_cell_b2 must be a C x R x E matrix of finite non-negative numbers")
    return ev


def _merge_routing_evidence(evidence_docs):
    from .pact_routed_tiered_dp import ROUTING_EVIDENCE_KIND, ROUTING_EVIDENCE_SCHEMA

    unit_exposure, stacks = {}, {}
    for ev in evidence_docs:
        require(isinstance(ev, dict) and set(ev.keys()) == _ROUTING_EVIDENCE_KEYS,
                "invalid routing_evidence fields")
        require(ev["schema"] == ROUTING_EVIDENCE_SCHEMA,
                f"unsupported routing_evidence schema {ev['schema']!r}")
        require(ev["evidence_kind"] == ROUTING_EVIDENCE_KIND,
                f"unsupported routing_evidence evidence_kind {ev['evidence_kind']!r}")
        require(isinstance(ev["unit_exposure"], dict) and isinstance(ev["stacks"], dict),
                "routing_evidence unit_exposure and stacks must be dicts")
        for unit, count in ev["unit_exposure"].items():
            require(isinstance(unit, str) and unit not in unit_exposure and type(count) is int and count >= 0,
                    f"invalid or duplicate routing_evidence.unit_exposure at {unit!r}")
            unit_exposure[unit] = count
        for stack, srec in ev["stacks"].items():
            require(isinstance(stack, str) and stack not in stacks and isinstance(srec, dict),
                    f"invalid or duplicate routing_evidence.stacks at {stack!r}")
            stacks[stack] = srec
    return dict(
        schema=ROUTING_EVIDENCE_SCHEMA,
        evidence_kind=ROUTING_EVIDENCE_KIND,
        unit_exposure=unit_exposure,
        stacks=stacks,
    )


def _parse_pqx_unit_menu(name, unit, menu, *, compat_profile, tokens, v11, unified_memory=None):
    """Parse one unit's raw PQX sensitivity menu into ``(admitted_costs, escapes)`` with uniform fail-closed rules."""
    from .pact_continuous_surface import require_b2_measurement
    from .pact_v2_binder import extended_assignment_rate, unit_allows_half_bits
    from .pqx_spec import (HOST_BF16_FORMAT, LOOKUP_STRUCTURES, NATIVE_LEAF_FORMATS,
                           parse_exl3_format_name, pqx_lookup_bytes)
    from .urtq_spec import MXL1_TOKEN, is_mxl1_format_name, is_urtq_format_name, parse_mxl1_format_name, parse_urtq_format_name

    shape = [unit["out_features"], unit["in_features"]]
    lookup = unit.get("structure") in LOOKUP_STRUCTURES
    unit_costs, unit_escapes = {}, {}
    for fmt, row in menu.items():
        for bad_key in _FORBIDDEN_RAW_ROW_PRIOR_KEYS:
            require(bad_key not in row, f"{name}/{fmt}: raw sensitivity row must not carry {bad_key}")
        if lookup:
            layout = pqx_lookup_bytes(name, unit, fmt, unified_memory, require=require)
        lattice = is_mxl1_format_name(fmt)
        if lattice:
            from .mxl1 import layout_for
            require(MXL1_TOKEN in tokens and row.get("mxl1") == unit.get("mxl1"), f"{name}: MXL1 plane differs from schedule")
            layout_for(shape[1], shape[0], parse_mxl1_format_name(fmt), row.get("mxl1"))
        native = lattice or is_urtq_format_name(fmt)
        rate = (None if lookup or fmt in NATIVE_LEAF_FORMATS else parse_mxl1_format_name(fmt) if lattice
                else parse_urtq_format_name(fmt, allow_v11=v11) if native
                else extended_assignment_rate(fmt, compat_profile, tokens).k if fmt.startswith("EXL3_EXT_")
                else parse_exl3_format_name(fmt))
        if native:
            require("guard" in row, f"{name}/{fmt}: an URTQ1 price row without its row-collapse verdict")
        if lookup and "guard" in row:
            require(isinstance(row["guard"], dict) and isinstance(row["guard"].get("reasons"), (list, tuple)),
                    f"{name}/{fmt}: invalid lookup guard")
        guard = row["guard"] if (native or (lookup and "guard" in row)) and row["guard"]["reasons"] else {}
        if msg := wire_health(row):
            guard = dict(guard, wire_health=msg)
        if guard:
            unit_escapes[fmt] = guard
            continue
        require_b2_measurement(row)
        b2 = row.get("b2")
        if lookup:
            require(row.get("shape") == shape and all(type(n) is int for n in row["shape"])
                    and (fmt not in ("BF16", HOST_BF16_FORMAT) or b2 == 0)
                    and row.get("pricing_basis") in (None, "lossless", "hessian", "diag_fisher", "measured_kl")
                    and all(type(row[k]) is int and row[k] == getattr(layout, k)
                            for k in ("disk_bytes", "resident_bytes") if k in row),
                    f"invalid lookup B2 shape, loss or bytes at {name}/{fmt}")
        require(type(b2) in (int, float) and isfinite(b2) and b2 >= 0 and row.get("shape", shape) == shape,
                f"invalid B2 at {name}/{fmt}")
        if type(rate) is not float or unit_allows_half_bits(unit, name, native=native):
            unit_costs[fmt] = dict(row)
    require(unit_costs, f"{name}: every URTQ1 rate escapes; give it a native FP8 or BF16 format")
    return unit_costs, unit_escapes


def _apply_pqx_routing_prior(units, costs, routing_evidence, beta, *, allow_v11=False, objective=None, census=False):
    """Apply the closed-form 2-level rate-shape Bühlmann–Straub Empirical-Bayes routing prior to every routed MoE stack.

    Reconciles per-projection span exposures and per-cell span B2 totals against pinned unit prices, derives one
    stack-level shrinkage constant ``k = w / t`` from common admitted positive-pool cells (falling back to
    ``mode="full_pool", k=None`` when ``t <= 0``), fits one shared scalar expert sensitivity ``theta_e``, reconstructs
    guard-escape-unbiased rate shapes ``s_pool`` in both terms of the ``beta``-uniform mixture without clipping
    non-monotone steps, leaves ``BF16`` untouched, and returns compact per-stack provenance.
    """
    from .pqx_spec import resolve_moe_expert_role
    from .urtq_spec import parse_urtq_format_name, quantized_format_q256
    from .pact_routed_tiered_dp import (
        DEFAULT_MIN_RUNG_Q256, ROUTING_EVIDENCE_KIND, ROUTING_PRIOR_SCHEMA, ROUTING_PRIOR_SOURCE,
        apply_buhlmann_straub_rate_shape_prior, buhlmann_straub_rate_shape_moments,
        pooled_rate_prices, reference_moments,
    )

    require(type(beta) in (int, float) and isfinite(beta) and 0.0 < beta < 1.0,
            "routing_prior_beta must lie in (0, 1)")
    beta = float(beta)

    stack_units = defaultdict(lambda: defaultdict(dict))
    routed_names = set()
    for name, unit in units.items():
        if unit.get("structure") != "routed_moe":
            continue
        routed_names.add(name)
        role = resolve_moe_expert_role(name, unit)
        require(role is not None, f"{name}: routed_moe unit cannot resolve MoE expert role")
        stack, expert_id, proj = role
        require(proj not in stack_units[stack][expert_id], f"{name}: duplicate MoE role {role}")
        stack_units[stack][expert_id][proj] = name

    unit_exposure = routing_evidence["unit_exposure"]
    stacks_ev = routing_evidence["stacks"]
    require(set(unit_exposure.keys()) == routed_names,
            "routing_evidence.unit_exposure does not match the routed_moe unit roster")
    require(set(stacks_ev.keys()) == set(stack_units.keys()),
            "routing_evidence.stacks does not cover all routed_moe stacks")

    for name in sorted(routed_names):
        if unit_exposure[name] == 0:
            for fmt, row in costs[name].items():
                if fmt != "BF16":
                    require(float(row["b2"]) == 0.0,
                            f"{name}/{fmt}: zero-exposure routed MoE unit has nonzero raw B2")

    stacks_provenance = {}
    for stack, by_expert in sorted(stack_units.items()):
        srec = stacks_ev[stack]
        require(isinstance(srec, dict) and set(srec.keys()) == _ROUTING_STACK_EVIDENCE_KEYS,
                f"{stack}: invalid routing_evidence stack fields")
        experts = sorted(by_expert)
        require(len(experts) >= 2 and srec["experts"] == experts,
                f"{stack}: routing_evidence experts must match all {len(experts)} stack experts (>= 2)")
        proj_sets = {tuple(sorted(by_expert[e])) for e in experts}
        require(len(proj_sets) == 1, f"{stack}: routed experts differ in projection roles")
        projections = list(next(iter(proj_sets)))
        require(bool(projections) and srec["projections"] == projections,
                f"{stack}: routing_evidence projections differ from stack projections")

        spans = srec["spans"]
        span_weights = srec["span_weights"]
        require(isinstance(spans, list) and len(spans) >= 2
                and all(isinstance(s, list) and len(s) == 2 and all(type(x) is int for x in s) and 0 <= s[0] < s[1] for s in spans)
                and spans[0][0] == 0
                and all(a[1] == b[0] for a, b in zip(spans, spans[1:])),
                f"{stack}: routing_evidence spans must be at least two contiguous row spans starting at 0")
        n_spans, n_experts, n_proj = len(spans), len(experts), len(projections)
        require(isinstance(span_weights, list) and len(span_weights) == n_spans
                and all(type(w) is int and w > 0 for w in span_weights),
                f"{stack}: routing_evidence span_weights must hold positive integers matching spans")

        exp_mat = srec["span_exposure"]
        require(isinstance(exp_mat, list) and len(exp_mat) == n_proj
                and all(isinstance(p_rows, list) and len(p_rows) == n_spans
                        and all(isinstance(row, list) and len(row) == n_experts
                                and all(type(x) is int and x >= 0 for x in row) for row in p_rows)
                        for p_rows in exp_mat),
                f"{stack}: routing_evidence span_exposure must be a P x R x E matrix of non-negative ints")

        for pi, proj in enumerate(projections):
            for ei, e in enumerate(experts):
                u = by_expert[e][proj]
                want_exp = unit_exposure[u]
                got_exp = sum(exp_mat[pi][r][ei] for r in range(n_spans))
                require(got_exp == want_exp,
                        f"{stack}.{proj} expert {e}: span_exposure ({got_exp}) disagrees with unit_exposure ({want_exp})")

        expected_cells = []
        for proj in projections:
            active_e = [e for e in experts if unit_exposure[by_expert[e][proj]] > 0]
            require(bool(active_e), f"{stack}.{proj}: no active routed expert")
            common_p = sorted(set.intersection(*({f for f in costs[by_expert[e][proj]] if f != "BF16"} for e in active_e)))
            for fmt in common_p:
                if any(float(costs[by_expert[e][proj]][fmt]["b2"]) > 0.0 for e in active_e):
                    expected_cells.append([proj, fmt])
        require(bool(expected_cells), f"{stack}: no common admitted positive-B2 quantized cell")
        if census:
            span_cell_b2 = [[[costs[u][fmt]["span_b2"][r] if unit_exposure[u] else 0.
                              for u in (by_expert[e][proj] for e in experts)] for r in range(n_spans)]
                            for proj, fmt in expected_cells]
        else:
            require(srec["cells"] == expected_cells,
                    f"{stack}: routing_evidence cells differ from expected common positive-B2 cells")
            span_cell_b2 = srec["span_cell_b2"]
        require(isinstance(span_cell_b2, list) and len(span_cell_b2) == len(expected_cells)
                and all(isinstance(c_rows, list) and len(c_rows) == n_spans
                        and all(isinstance(row, list) and len(row) == n_experts
                                and all(type(x) in (int, float) and isfinite(x) and x >= 0.0 for x in row) for row in c_rows)
                        for c_rows in span_cell_b2),
                f"{stack}: routing_evidence span_cell_b2 must be a C x R x E matrix of finite non-negative numbers")

        proj_idx = {p: pi for pi, p in enumerate(projections)}
        total_w = sum(span_weights)
        for ci, (proj, fmt) in enumerate(expected_cells):
            pi = proj_idx[proj]
            for ei, e in enumerate(experts):
                u = by_expert[e][proj]
                if unit_exposure[u] == 0:
                    require(all(span_cell_b2[ci][r][ei] == 0.0 for r in range(n_spans)),
                            f"{stack}.{proj}/{fmt} expert {e}: zero-exposure span_cell_b2 must be zero")
                    continue
                for r in range(n_spans):
                    require(not (exp_mat[pi][r][ei] == 0 and span_cell_b2[ci][r][ei] > 0.0),
                            f"{stack}.{proj}/{fmt} expert {e} span {spans[r]}: zero-exposure span cell has nonzero B2")
                reconciled_b2 = float(sum(Fraction(span_weights[r], total_w) * Fraction(span_cell_b2[ci][r][ei]) for r in range(n_spans)))
                cost_b2 = float(costs[u][fmt]["b2"])
                require(reconciled_b2 == cost_b2,
                        f"{stack}.{proj}/{fmt} expert {e}: weighted span_cell_b2 ({reconciled_b2}) disagrees with b2 ({cost_b2})")

        all_cells, cell_proj_index, cell_b2_raw, avail_mask = [], [], [], []
        for pi, proj in enumerate(projections):
            members = [by_expert[e][proj] for e in experts]
            target_fmts = sorted({f for m in members for f in costs[m] if f != "BF16"})
            require(bool(target_fmts), f"{stack}.{proj}: routed MoE cohort has no quantized formats to price")
            for fmt in target_fmts:
                all_cells.append((proj, fmt))
                cell_proj_index.append(pi)
                avail_mask.append([fmt in costs[m] for m in members])
                cell_b2_raw.append([float(costs[m][fmt]["b2"]) if fmt in costs[m] else 0.0 for m in members])

        proj_exposure = [[unit_exposure[by_expert[e][proj]] for e in experts] for proj in projections]
        cell_to_idx = {cell: ci for ci, cell in enumerate(all_cells)}
        if objective:
            rates = [parse_urtq_format_name(f, allow_v11=allow_v11) for _, f in all_cells]
            common = set.intersection(*(set(costs[u]) for group in by_expert.values() for u in group.values()))
            refs = [(r, f) for r, (_, f) in zip(rates, all_cells) if f in common and r * 256 >= DEFAULT_MIN_RUNG_Q256]
            require(refs, f"{stack}: flip_mu requires a common reference at or above R{DEFAULT_MIN_RUNG_Q256}")
            ref = min(refs)[1]
            reference = dict(zip(map(tuple, expected_cells), span_cell_b2))
            moments = reference_moments(exp_mat, [reference.get((p, ref), [[0] * n_experts] * n_spans) for p in projections], span_weights)
            s_pool, planned = pooled_rate_prices(proj_exposure, cell_b2_raw, avail_mask, cell_proj_index, rates,
                                                 k=moments.k, beta=beta, mu=objective["mu"], stacks=len(stack_units))
        else:
            cell_span_exposure = [exp_mat[proj_idx[proj]] for proj, _ in expected_cells]
            moments = buhlmann_straub_rate_shape_moments(cell_span_exposure, span_cell_b2, span_weights)
            common_indices = [cell_to_idx[(proj, fmt)] for proj, fmt in expected_cells]
            _, s_pool, planned = apply_buhlmann_straub_rate_shape_prior(
                proj_exposure, cell_b2_raw, cell_proj_index, common_indices,
                k=moments.k, beta=beta, available_mask=avail_mask,
            )

        monotonicity_inversions = 0
        for proj in projections:
            by_q = defaultdict(list)
            for ci, (cp, fmt) in enumerate(all_cells):
                if cp != proj:
                    continue
                q256 = quantized_format_q256(fmt, allow_v11=allow_v11)
                if q256 is not None:
                    by_q[q256].append(float(s_pool[ci]))
            ordered_q = sorted(by_q)
            for qa, qb in zip(ordered_q, ordered_q[1:]):
                if any(sb > sa for sa in by_q[qa] for sb in by_q[qb]):
                    monotonicity_inversions += 1

        stacks_provenance[stack] = dict(asdict(moments), cells=expected_cells, monotonicity_inversions=monotonicity_inversions)

        for ci, (proj, fmt) in enumerate(all_cells):
            for ei, e in enumerate(experts):
                if avail_mask[ci][ei]:
                    u = by_expert[e][proj]
                    costs[u][fmt] = dict(costs[u][fmt], b2=float(planned[ci, ei]))

    return dict(
        schema=ROUTING_PRIOR_SCHEMA,
        source=ROUTING_PRIOR_SOURCE,
        evidence_kind=ROUTING_EVIDENCE_KIND,
        beta=beta,
        stacks=stacks_provenance,
        **({"objective": objective} if objective else {}),
    )


class SparseReleaseCosts(dict):
    """Only the in-memory result of the verified sparse fit can authorize a sparse sensitivity pin."""


def _sensitivity(root, ref, sparse):
    doc = read_pin(root, ref)
    valid = (not {"not_encoded", "routing_prior"} & doc.keys() if sparse is None
             else isinstance(sparse, SparseReleaseCosts) and codec.sha256(sparse) == ref["sha256"])
    require("sparse_evidence" not in doc and valid,
            "sparse pool evidence requires executable sparse pricing from the pinned pool")
    return doc


def _check_pqx_roster(spec, base, costs, escapes, missing):
    require(isinstance(missing, dict) and (not missing or "topology" in spec and missing.keys() <= costs.keys()),
            "unknown not_encoded units")
    if "topology" not in spec:
        return
    planned = read_pin(base, spec["topology"])
    require(codec.sha256(planned) == spec["topology_sha256"], "the PQX topology is not that of the plan")
    members = [name for block in planned["blocks"] for name in block["members"]]
    require(len(members) == len(spec["units"]) and set(members) == spec["units"].keys(), "invalid planned PQX unit roster")
    for block in planned["blocks"]:
        menu = {fmt for _, fmt in block["candidate_formats"]}
        for name in block["members"]:
            if name not in costs:  # Replay checks the routed units.
                continue
            offered, rejected, absent = costs[name].keys(), escapes.get(name, {}).keys(), missing.get(name, ())
            require(isinstance(absent, (list, tuple)) and all(isinstance(f, str) for f in absent)
                    and len(offered) + len(rejected) + len(absent) == len(menu) and offered | rejected | set(absent) == menu,
                    f"{name}: B2 cells differ from the planned menu")


def _routing_prior(spec, costs, evidence_docs, unrouted, v11, sparse):
    beta = spec.get("routing_prior_beta", DEFAULT_ROUTING_PRIOR_BETA)
    if sparse and "routing_prior" in sparse:
        prior = sparse["routing_prior"]
        require(not evidence_docs, "cannot apply a second routing prior to sparse prices")
        require(prior["beta"] == beta and prior.get("objective") == pooled_objective(spec, sparse=True), "sparse pricing inputs changed")
        return prior
    merged = _merge_routing_evidence(evidence_docs)
    for name in sorted(unrouted & merged["unit_exposure"].keys()):
        require(merged["unit_exposure"][name] == 0,
                f"{name}: unrouted expert cannot have positive routing_evidence.unit_exposure")
    return _apply_pqx_routing_prior(spec["units"], costs, merged, beta, allow_v11=v11, objective=pooled_objective(spec), census=sparse is not None)


def verify_pqx_routing_prior(schedule, prices_inputs, root, *, sparse=None):
    """Recompute and verify ``schedule['routing_prior']``, routed admitted menus, escapes and losses against pinned sensitivity."""
    from .pact_campaign_io import campaign_json
    from .pact_v2_binder import pqx_cohorts, pqx_schedule_policy
    from .urtq_spec import URTQ1_QUARTER_RATES_TOKEN

    require("zero_visit_prior_beta" not in prices_inputs,
            "legacy zero_visit_prior_beta is removed; use routing_prior_beta")
    compat_profile, must_understand, _, _ = pqx_schedule_policy(prices_inputs)
    tokens = frozenset(must_understand)
    v11 = URTQ1_QUARTER_RATES_TOKEN in tokens
    units = prices_inputs["units"]
    routed_units = {n for n, u in units.items() if u.get("structure") == "routed_moe"}
    require(bool(routed_units), "verify_pqx_routing_prior requires routed_moe units")
    gated = prices_inputs.get("gated", True)
    require(schedule.get("gated", True) == gated, "schedule gated differs from priced inputs")

    raw_costs, expected_escapes, evidence_docs, unrouted = {}, {}, [], set()
    for ref in prices_inputs["sensitivity"]:
        doc = _sensitivity(root, ref, sparse)
        doc_unrouted = doc.get("unrouted_units")
        if doc_unrouted is not None:
            require(isinstance(doc_unrouted, list) and all(isinstance(n, str) for n in doc_unrouted),
                    "invalid unrouted_units")
            unrouted.update(doc_unrouted)
        doc_routed = [n for n in doc["per_unit"] if n in routed_units]
        if doc_routed and "routing_prior" not in doc:
            require("routing_evidence" in doc, "pinned sensitivity document lacks routing_evidence")
            evidence_docs.append(_validate_doc_routing_evidence(doc, doc_routed, units))
        else:
            require("routing_evidence" not in doc,
                    "non-routed sensitivity document must not carry routing_evidence")
        for name in doc_routed:
            require(name not in raw_costs, f"duplicate B2 unit {name}")
            unit_costs, unit_escapes = _parse_pqx_unit_menu(
                name, units[name], doc["per_unit"][name],
                compat_profile=compat_profile, tokens=tokens, v11=v11,
            )
            raw_costs[name] = unit_costs
            if unit_escapes:
                expected_escapes[name] = unit_escapes
    require(raw_costs.keys() == routed_units, "pinned sensitivity documents do not cover all routed_moe units")
    missing = sparse["not_encoded"] if sparse else {}
    require(schedule.get("not_encoded") == (missing if sparse and "routing_prior" in sparse else None),
            "schedule not_encoded differs from the pinned pool")
    _check_pqx_roster(prices_inputs, root, raw_costs, expected_escapes, missing)
    expected_prior = _routing_prior(prices_inputs, raw_costs, evidence_docs, unrouted, v11, sparse)
    require(schedule.get("routing_prior") == campaign_json(codec.encoded(expected_prior)),
            "schedule routing_prior differs from recomputed pinned sensitivity moments")

    sched_escapes = schedule.get("row_collapse_escapes", {})
    require(isinstance(sched_escapes, dict), "invalid schedule row_collapse_escapes")
    for name in sorted(routed_units):
        want_esc = campaign_json(codec.encoded(expected_escapes.get(name, {})))
        got_esc = sched_escapes.get(name, {})
        require(got_esc == want_esc, f"{name}: schedule row_collapse_escapes differs from pinned sensitivity")

    allowed = set(prices_inputs["allowed_formats"]) if "allowed_formats" in prices_inputs else None
    routed_groups, _ = pqx_cohorts(
        {n: units[n] for n in routed_units}, gated,
        compat_profile=compat_profile, must_understand=must_understand,
    )
    expected_menus = {}
    for members in routed_groups:
        fmts = sorted(set.intersection(*(set(raw_costs[m]) for m in members)))
        if allowed is not None:
            fmts = [f for f in fmts if f in allowed]
        require(bool(fmts), f"no admitted routed option for {members}")
        expected_menus[frozenset(members)] = {
            tuple(sorted((m, fmt) for m in members)): str(sum(Fraction(raw_costs[m][fmt]["b2"]) for m in members))
            for fmt in fmts
        }

    actual_menus = {}
    for menu in schedule["blocks"]:
        require(isinstance(menu, list) and bool(menu), "empty block menu in schedule")
        members = frozenset(menu[0]["assignment"])
        if not (members & routed_units):
            continue
        require(members <= routed_units, f"schedule block mixes routed and non-routed units: {sorted(members)}")
        require(members not in actual_menus, f"duplicate routed block menu for {sorted(members)}")
        opts = {}
        for opt in menu:
            key = tuple(sorted(opt["assignment"].items()))
            require(frozenset(opt["assignment"]) == members and key not in opts,
                    f"invalid or duplicate routed option in block {sorted(members)}")
            opts[key] = opt["loss"]
        actual_menus[members] = opts
    require(actual_menus == expected_menus,
            "schedule routed block menus or losses differ from recomputed pinned sensitivity")


@pricing_scope()
def assemble_pqx_prices(spec, base, output, *, gate_estimator=GATE_ESTIMATOR, sparse=None):
    """The PQX lane: URTQ1, native FP8, BF16 and legacy EXL3 (mul1/RTQ1) rows, all priced by measured B2."""
    from .urtq_spec import URTQ1_QUARTER_RATES_TOKEN
    from .pqx_spec import LOOKUP_STRUCTURES, pqx_check_partition
    from .pact_continuous_surface import measurement_protocol, require_one_weight_delta
    from .pact_v2_binder import (PQX_BYTE_SCOPE, PQX_COMPAT_STRICT, pqx_fixed_bytes, pqx_schedule_policy,
                                 unit_allows_half_bits)

    require("zero_visit_prior_beta" not in spec, "legacy zero_visit_prior_beta is removed; use routing_prior_beta")
    if "routing_prior_beta" in spec:
        beta_spec = spec["routing_prior_beta"]
        require(type(beta_spec) in (int, float) and isfinite(beta_spec) and 0.0 < beta_spec < 1.0,
                "routing_prior_beta must lie in (0, 1)")
    compat_profile, must_understand, max_buckets, _ = pqx_schedule_policy(spec)
    tokens = frozenset(must_understand)
    v11 = URTQ1_QUARTER_RATES_TOKEN in tokens
    units, costs, protocol, contracts = spec["units"], {}, None, {}
    fixed = {k: spec[k] for k in ("fixed_wire", "fixed_resident", "embedding", "ngram", "tables", "unified_memory") if k in spec}
    wire, resident = pqx_fixed_bytes(fixed, units=units)
    require(spec.get("q_half_bits", True) or not any(unit_allows_half_bits(u, n, native=True) for n, u in units.items()
                                                     if u.get("structure") not in LOOKUP_STRUCTURES),
            "q_half_bits is false, but a unit allows half rates")
    unrouted, escapes, evidence_docs, recorded_visits, routed_docs_without_evidence = set(), {}, [], {}, False
    for ref in spec["sensitivity"]:
        doc = _sensitivity(base, ref, sparse)
        scope = doc.get("token_scope", "all")
        require(scope in ("all", "completion") and scope == spec.get("token_scope", scope), "different B2 token_scope")
        if "decode_always_a16" in doc:
            doc_decode_a16 = doc["decode_always_a16"]
            require(doc_decode_a16 is True, "invalid B2 decode_always_a16")
        else:
            doc_decode_a16 = False
        if "decode_always_a16" in spec:
            require(type(spec["decode_always_a16"]) is bool and doc_decode_a16 == spec["decode_always_a16"],
                    "different B2 decode_always_a16")
        draw = (scope, doc_decode_a16, *(doc.get(k) for k in ("plan_inputs_sha256", "weights_sha256",
                                                              "routing_traces_sha256", "fit_ids_sha256",
                                                              "sequence_batch")))
        if "k_probes" in doc:
            draw += measurement_protocol(doc)
            require_one_weight_delta(contracts, doc, "different PQX B2 draw or token_scope",
                                     gate_estimator=gate_estimator)
        require(protocol in (None, draw), "different PQX B2 draw or token_scope")
        protocol = draw
        doc_unrouted = doc.get("unrouted_units")
        if doc_unrouted is not None:
            require(isinstance(doc_unrouted, list) and all(isinstance(n, str) for n in doc_unrouted),
                    "invalid unrouted_units")
            unrouted.update(doc_unrouted)
        doc_routed = [n for n in doc["per_unit"] if n in units and units[n].get("structure") == "routed_moe"]
        if "sequences_with_gradient" in doc:
            swg = doc["sequences_with_gradient"]
            require(isinstance(swg, dict), "invalid sequences_with_gradient")
            for n in doc_routed:
                if n in swg:
                    require(type(swg[n]) is int and swg[n] >= 0, f"invalid sequences_with_gradient at {n}")
                    recorded_visits[n] = swg[n]
        if "routing_evidence" in doc:
            require(bool(doc_routed), "non-routed sensitivity document must not carry routing_evidence")
            evidence_docs.append(_validate_doc_routing_evidence(doc, doc_routed, units))
        elif doc_routed:
            routed_docs_without_evidence = True
        for name, menu in doc["per_unit"].items():
            require(name in units and name not in costs, f"unknown or duplicate B2 unit {name}")
            unit_costs, unit_escapes = _parse_pqx_unit_menu(
                name, units[name], menu,
                compat_profile=compat_profile, tokens=tokens, v11=v11,
                unified_memory=fixed.get("unified_memory"),
            )
            costs[name] = unit_costs
            if unit_escapes:
                escapes[name] = unit_escapes
    require(costs.keys() == units.keys() and costs, "incomplete PQX B2 unit roster")
    missing = sparse["not_encoded"] if sparse else {}
    _check_pqx_roster(spec, base, costs, escapes, missing)
    routed_names = {n for n, u in units.items() if u.get("structure") == "routed_moe"}
    objective = pooled_objective(spec)
    require(not objective or routed_names, "flip_mu requires routed MoE units")
    routing_prior = None
    if routed_names:
        any_zero_b2 = any(
            bool(qfmts) and all(costs[n][f]["b2"] == 0 for f in qfmts)
            for n in routed_names for qfmts in ([f for f in costs[n] if f != "BF16"],)
        )
        any_zero_visit = any(recorded_visits.get(n) == 0 for n in routed_names)
        needs_routing_prior = (
            bool(evidence_docs) or ("routing_prior_beta" in spec) or objective
            or any_zero_b2 or any_zero_visit or bool(unrouted & routed_names)
        )
        if needs_routing_prior or sparse:
            require(sparse or (bool(evidence_docs) and not routed_docs_without_evidence),
                    "routed_moe pricing requires complete multi-span routing_evidence")
            routing_prior = _routing_prior(spec, costs, evidence_docs, unrouted, v11, sparse)
    else:
        require(not evidence_docs, "routing_evidence supplied without routed_moe units")
    gated = spec.get("gated", True)
    fused = spec.get("fused_groups", [])
    if fused and "allowed_formats" in spec:  # Prune whole tuples only inside the allowed menu, so pruning stays exact.
        for name in {m for g in fused for m in g["members"]}:
            costs[name] = {f: row for f, row in costs[name].items() if f in spec["allowed_formats"]}
    blocks = pqx_block_options(units, costs, gated=gated, degree=len(resident), phase_ms=spec.get("phase_ms", {"capacity": 0}),
                                compat_profile=compat_profile, must_understand=must_understand, fused_groups=fused,
                                runtime=spec.get("runtime"), serving_target=spec.get("serving_target"),
                                unified_memory=fixed.get("unified_memory"))
    part = {k: spec[k] for k in ("partition", "release_topology", "codec_family") if k in spec}
    if "partition" in part:
        pqx_check_partition(part["partition"], units, len(resident))
    schedule = dict(lane="pqx", byte_scope=PQX_BYTE_SCOPE, units=units, gated=gated, blocks=list(blocks),
                    fixed=fixed, fixed_wire=wire, fixed_resident=resident, token_scope=protocol[0], **part)
    if protocol[1]:
        schedule["decode_always_a16"] = True
    if routing_prior is not None:
        schedule["routing_prior"] = routing_prior
    if escapes:
        schedule["row_collapse_escapes"] = escapes
    if sparse and "routing_prior" in sparse:
        schedule["not_encoded"] = missing
    if compat_profile != PQX_COMPAT_STRICT or must_understand:
        schedule.update(compat_profile=compat_profile, must_understand=must_understand)
    if max_buckets is not None:
        schedule["max_buckets_per_layer"] = max_buckets
    if spec.get("runtime"):
        schedule["runtime"] = spec["runtime"]
    if fused:
        schedule["fused_groups"] = fused
        if any(o["time_source"] == "isolated" for menu in schedule["blocks"] for o in menu if len(o["assignment"]) > 1
               and any(set(o["assignment"]) == set(g["members"]) for g in fused)):
            schedule["latency"] = "UNMEASURED"
    if "allowed_formats" in spec:
        schedule = subset_priced_schedule(schedule, spec["allowed_formats"])
    ref = write(output, "schedule.json", codec.encoded(schedule))
    return write(output, "prices.json", codec.encoded(dict(lane="pqx", schedule=ref, inputs=spec)))


def assemble_prices(spec, base, output, launch_agreement=None, operative_scales=None, *, replay_recipe=None):
    require(spec.get("lane", "pqx") == "pqx" and not {"scope", "receipt"} & spec.keys(),
            "pricing requires a PQX plan without legacy commingling inputs")
    return assemble_pqx_prices(spec, base, output)
