"""Bind measured B2, isolated latency, resident storage and actual wire frames to one schedule."""
from collections import defaultdict
from math import isclose, isfinite

from .digests import DIRECT_ASCII_STRICT as codec, is_sha256hex
from .pact_campaign_io import (
    GATE_ESTIMATOR, wire_health, campaign_experts, cell_attests_launch, read_pin, recorded_wave2c, require, sensitivity_shards_digest, write,
)
from .pact_campaign_mixed import pqx_block_options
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


_ZERO_VISIT_PRIOR_SOURCE = "layer_median_sensitivity"
_ZERO_VISIT_PRIOR_KEYS = frozenset({
    "visit_count", "routing_mass", "prior_beta", "prior_source", "zero_visit", "raw_b2",
})


def _validate_row_zero_visit_prior(name, fmt, row, expected_beta):
    if "zero_visit_prior" not in row:
        return None
    require(fmt != "BF16", f"{name}/{fmt}: BF16 rows must not carry zero_visit_prior")
    prior = row["zero_visit_prior"]
    require(isinstance(prior, dict) and set(prior.keys()) == _ZERO_VISIT_PRIOR_KEYS,
            f"{name}/{fmt}: invalid zero_visit_prior provenance keys")
    vc = prior["visit_count"]
    rm = prior["routing_mass"]
    beta = prior["prior_beta"]
    src = prior["prior_source"]
    zv = prior["zero_visit"]
    raw_b2 = prior["raw_b2"]
    require(type(zv) is bool, f"{name}/{fmt}: zero_visit_prior.zero_visit must be a bool")
    require(type(rm) in (int, float) and isfinite(rm) and rm >= 0.0,
            f"{name}/{fmt}: zero_visit_prior.routing_mass must be finite and nonnegative")
    require(type(raw_b2) in (int, float) and isfinite(raw_b2) and raw_b2 >= 0.0,
            f"{name}/{fmt}: zero_visit_prior.raw_b2 must be finite and nonnegative")
    require(type(beta) in (int, float) and isfinite(beta) and isclose(float(beta), expected_beta, rel_tol=0.0, abs_tol=1e-12),
            f"{name}/{fmt}: zero_visit_prior.prior_beta ({beta}) differs from spec prior_beta ({expected_beta})")
    require(src == _ZERO_VISIT_PRIOR_SOURCE,
            f"{name}/{fmt}: zero_visit_prior.prior_source must be {_ZERO_VISIT_PRIOR_SOURCE!r}")
    if zv:
        require(type(vc) is int and vc == 0, f"{name}/{fmt}: zero_visit_prior.visit_count must be 0 when zero_visit is True")
        require(float(rm) == 0.0, f"{name}/{fmt}: zero_visit_prior.routing_mass must be 0.0 when zero_visit is True")
        require(float(raw_b2) == 0.0, f"{name}/{fmt}: zero_visit_prior.raw_b2 must be 0.0 when zero_visit is True")
        require(row["b2"] > 0.0, f"{name}/{fmt}: priored zero-visit expert cannot keep b2 == 0")
    else:
        require(vc is None or (type(vc) is int and vc > 0),
                f"{name}/{fmt}: zero_visit_prior.visit_count must be None or a positive int when zero_visit is False")
        require(float(rm) > 0.0, f"{name}/{fmt}: zero_visit_prior.routing_mass must be positive when zero_visit is False")
    return prior


def _apply_pqx_zero_visit_prior(units, costs, visits, routing_mass, unrouted, spec):
    """Apply the ``pact_routed_tiered_dp`` ``beta = 0.15`` uniform + layer-median prior to zero-visit MoE experts.

    Refuses unpriored zero prices across all quantized rates on any ``routed_moe`` unit unless visit count and
    prior provenance are recorded, preserves full layer cohort ``routing_mass`` and expert count ``E`` across mixed
    menus, and reconstructs every cohort in a single pass from raw observations so pre-priored rows are verified
    without double-application.
    """
    from .pqx_spec import resolve_moe_expert_role
    from .pact_routed_tiered_dp import DEFAULT_PRIOR_BETA, apply_zero_visit_prior

    prior_beta = spec.get("zero_visit_prior_beta", DEFAULT_PRIOR_BETA)
    require(type(prior_beta) in (int, float) and isfinite(prior_beta) and 0.0 < prior_beta < 1.0,
            "zero_visit_prior_beta must lie in (0, 1)")
    prior_beta = float(prior_beta)

    cohorts = defaultdict(list)
    needs_prior = set()
    pre_priored_units = {}
    for name, unit in units.items():
        if unit.get("structure") != "routed_moe":
            continue
        quant_fmts = [f for f in costs[name] if f != "BF16"]
        row_priors = {f: _validate_row_zero_visit_prior(name, f, costs[name][f], prior_beta) for f in costs[name]}
        has_any_prior = any(v is not None for v in row_priors.values())
        pre_priored = bool(quant_fmts) and all(row_priors[f] is not None for f in quant_fmts)
        require(not has_any_prior or pre_priored, f"{name}: partial zero_visit_prior provenance across formats")

        visit = visits.get(name)
        mass = routing_mass.get(name)
        if visit is not None and mass is not None:
            require((visit == 0) == (mass == 0.0),
                    f"{name}: inconsistent sequences_with_gradient={visit} and routing_mass={mass}")
        if name in unrouted:
            require(visit in (None, 0) and mass in (None, 0.0),
                    f"{name}: unrouted expert cannot have positive visits or routing_mass")
            visit = 0
        is_zero_visit = (visit == 0) or (mass == 0.0)
        all_zero_b2 = bool(quant_fmts) and all(costs[name][f]["b2"] == 0 for f in quant_fmts)

        if pre_priored:
            first = row_priors[quant_fmts[0]]
            vc = first["visit_count"]
            rm = float(first["routing_mass"])
            zv = first["zero_visit"]
            require(all(row_priors[f]["visit_count"] == vc
                        and isclose(float(row_priors[f]["routing_mass"]), rm, rel_tol=1e-9, abs_tol=1e-12)
                        and row_priors[f]["zero_visit"] is zv for f in quant_fmts),
                    f"{name}: conflicting zero_visit_prior metadata across formats")
            require(visit is None or vc == visit,
                    f"{name}: sequences_with_gradient disagrees with zero_visit_prior.visit_count")
            require(mass is None or isclose(float(mass), rm, rel_tol=1e-9, abs_tol=1e-12),
                    f"{name}: routing_mass disagrees with zero_visit_prior.routing_mass")
            require((visit is None or (visit == 0) == zv) and (mass is None or (mass == 0.0) == zv)
                    and ((name not in unrouted) or zv),
                    f"{name}: zero_visit_prior.zero_visit disagrees with observed visit/mass evidence")
            pre_priored_units[name] = dict(visit_count=vc, routing_mass=rm, prior_beta=prior_beta,
                                           prior_source=_ZERO_VISIT_PRIOR_SOURCE, prior_applied=True,
                                           zero_visit=zv)
        elif is_zero_visit:
            require(all_zero_b2, f"{name}: zero-visit routed MoE expert has nonzero raw B2 without prior provenance")
            needs_prior.add(name)
        elif all_zero_b2:
            require(visit is not None and visit > 0,
                    f"{name}: unpriored zero B2 across all rates for routed MoE expert without visit count or prior provenance")

        role = resolve_moe_expert_role(name, unit)
        require(role is not None, f"{name}: routed_moe unit cannot resolve MoE expert role")
        stack, expert_id, proj = role
        cohorts[stack, proj].append((expert_id, name))

    if not needs_prior and not pre_priored_units:
        return None

    provenance_units = {}
    for (stack, proj), entries in sorted(cohorts.items()):
        members = [name for _, name in sorted(entries)]
        zero_members = [m for m in members if m in needs_prior]
        pre_members = [m for m in members if m in pre_priored_units]
        if not zero_members and not pre_members:
            continue
        require(len(members) >= 2,
                f"{stack}.{proj}: cannot derive zero-visit prior for a single-expert cohort ({(zero_members or pre_members)[0]})")

        use_mass = all(m in routing_mass or m in pre_priored_units for m in members)
        if not use_mass:
            require(all(m in visits or m in unrouted for m in members),
                    f"{stack}.{proj}: missing visit counts for routed MoE siblings needed by zero-visit prior")
        mass_vec = [
            (float(routing_mass[m]) if m in routing_mass else float(pre_priored_units[m]["routing_mass"]))
            if use_mass else float(0 if m in unrouted else visits[m])
            for m in members
        ]
        require(any(v > 0.0 for v in mass_vec),
                f"{stack}.{proj}: all routed MoE experts have zero visits; cannot derive layer median sensitivity prior")

        quant_by_member = {m: {f for f in costs[m] if f != "BF16"} for m in members}
        target_fmts = sorted({f for m in (zero_members + pre_members) for f in quant_by_member[m]})
        require(bool(target_fmts), f"{stack}.{proj}: zero-visit routed MoE expert has no quantized formats to price")

        avail_mask = [[fmt in costs[m] for fmt in target_fmts] for m in members]
        raw_matrix = [
            [
                (float(costs[m][fmt]["zero_visit_prior"]["raw_b2"]) if m in pre_priored_units
                 else float(costs[m][fmt]["b2"]))
                if fmt in costs[m] else 0.0
                for fmt in target_fmts
            ]
            for m in members
        ]
        _, _, _, _, planned = apply_zero_visit_prior(
            mass_vec, raw_matrix, prior_beta=prior_beta, available_mask=avail_mask,
        )

        for idx, m in enumerate(members):
            is_zero = mass_vec[idx] == 0.0
            vc = (pre_priored_units[m]["visit_count"] if m in pre_priored_units
                  else (0 if m in unrouted else int(visits[m]) if m in visits else (0 if is_zero else None)))
            touched = False
            for j, fmt in enumerate(target_fmts):
                if not avail_mask[idx][j]:
                    continue
                touched = True
                adj = float(planned[idx, j])
                if is_zero:
                    require(adj > 0.0,
                            f"{m}/{fmt}: cannot derive nonzero zero-visit prior when active cohort siblings have zero B2")
                if m in pre_priored_units:
                    require(isclose(float(costs[m][fmt]["b2"]), adj, rel_tol=1e-9, abs_tol=1e-12),
                            f"{m}/{fmt}: pre-priored b2 ({costs[m][fmt]['b2']}) disagrees with single-pass zero-visit prior ({adj})")
                else:
                    prior_rec = dict(visit_count=vc, routing_mass=mass_vec[idx], prior_beta=prior_beta,
                                     prior_source=_ZERO_VISIT_PRIOR_SOURCE, zero_visit=is_zero,
                                     raw_b2=raw_matrix[idx][j])
                    costs[m][fmt] = dict(costs[m][fmt], b2=adj, zero_visit_prior=prior_rec)
            if touched:
                provenance_units[m] = dict(visit_count=vc, routing_mass=mass_vec[idx], prior_beta=prior_beta,
                                           prior_source=_ZERO_VISIT_PRIOR_SOURCE, prior_applied=True,
                                           zero_visit=is_zero)

    return dict(beta=prior_beta, source=_ZERO_VISIT_PRIOR_SOURCE, units=provenance_units)


@pricing_scope()
def assemble_pqx_prices(spec, base, output, *, gate_estimator=GATE_ESTIMATOR):
    """The PQX lane: URTQ1, native FP8, BF16 and legacy EXL3 (mul1/RTQ1) rows, all priced by measured B2."""
    from .urtq_spec import URTQ1_QUARTER_RATES_TOKEN, is_urtq_format_name, parse_urtq_format_name
    from .pqx_spec import (HOST_BF16_FORMAT, LOOKUP_STRUCTURES, NATIVE_LEAF_FORMATS,
                           pqx_check_partition, pqx_lookup_bytes, parse_exl3_format_name)
    from .pact_continuous_surface import measurement_protocol, require_b2_measurement, require_one_weight_delta
    from .pact_v2_binder import (PQX_BYTE_SCOPE, PQX_COMPAT_STRICT, pqx_fixed_bytes, pqx_schedule_policy,
                                 extended_assignment_rate, unit_allows_half_bits)

    compat_profile, must_understand, max_buckets, _ = pqx_schedule_policy(spec)
    tokens = frozenset(must_understand)
    v11 = URTQ1_QUARTER_RATES_TOKEN in tokens
    units, costs, protocol, contracts = spec["units"], {}, None, {}
    fixed = {k: spec[k] for k in ("fixed_wire", "fixed_resident", "embedding", "ngram", "tables", "unified_memory") if k in spec}
    wire, resident = pqx_fixed_bytes(fixed, units=units)
    require(spec.get("q_half_bits", True) or not any(unit_allows_half_bits(u, n, native=True) for n, u in units.items()
                                                     if u.get("structure") not in LOOKUP_STRUCTURES),
            "q_half_bits is false, but a unit allows half rates")
    visits, routing_mass, unrouted, escapes = {}, {}, set(), {}
    for ref in spec["sensitivity"]:
        doc = read_pin(base, ref)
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
        doc_visits = doc.get("sequences_with_gradient")
        if doc_visits is not None:
            require(isinstance(doc_visits, dict), "invalid sequences_with_gradient")
        doc_mass = doc.get("routing_mass")
        if doc_mass is not None:
            require(isinstance(doc_mass, dict), "invalid routing_mass")
        doc_unrouted = doc.get("unrouted_units")
        if doc_unrouted is not None:
            require(isinstance(doc_unrouted, list) and all(isinstance(n, str) for n in doc_unrouted),
                    "invalid unrouted_units")
            unrouted.update(doc_unrouted)
        for name, menu in doc["per_unit"].items():
            require(name in units and name not in costs, f"unknown or duplicate B2 unit {name}")
            if doc_visits is not None and name in doc_visits:
                v = doc_visits[name]
                require(type(v) is int and v >= 0, f"invalid sequences_with_gradient at {name}")
                visits[name] = v
            if doc_mass is not None and name in doc_mass:
                m = doc_mass[name]
                require(type(m) in (int, float) and isfinite(m) and m >= 0, f"invalid routing_mass at {name}")
                routing_mass[name] = float(m)
            unit = units[name]
            shape = [unit["out_features"], unit["in_features"]]
            costs[name] = {}
            lookup = unit.get("structure") in LOOKUP_STRUCTURES
            for fmt, row in menu.items():
                if lookup:
                    layout = pqx_lookup_bytes(name, unit, fmt, fixed.get("unified_memory"), require=require)
                rate = (None if lookup or fmt in NATIVE_LEAF_FORMATS else parse_urtq_format_name(fmt, allow_v11=v11) if is_urtq_format_name(fmt)
                        else extended_assignment_rate(fmt, compat_profile, tokens).k if fmt.startswith("EXL3_EXT_")
                        else parse_exl3_format_name(fmt))
                native = is_urtq_format_name(fmt)
                if native:
                    require("guard" in row, f"{name}/{fmt}: an URTQ1 price row without its row-collapse verdict")
                if lookup and "guard" in row:
                    require(isinstance(row["guard"], dict) and isinstance(row["guard"].get("reasons"), (list, tuple)),
                            f"{name}/{fmt}: invalid lookup guard")
                guard = row["guard"] if (native or (lookup and "guard" in row)) and row["guard"]["reasons"] else {}
                if msg := wire_health(row):
                    guard = dict(guard, wire_health=msg)
                if guard:
                    escapes.setdefault(name, {})[fmt] = guard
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
                    costs[name][fmt] = row
            require(costs[name], f"{name}: every URTQ1 rate escapes; give it a native FP8 or BF16 format")
    require(costs.keys() == units.keys() and costs, "incomplete PQX B2 unit roster")
    if "topology" in spec:  # Every cell that Stage 0 planned has a price or a recorded escape, and there is no other cell.
        planned = read_pin(base, spec["topology"])
        require(codec.sha256(planned) == spec["topology_sha256"], "the PQX topology is not that of the plan")
        for block in planned["blocks"]:
            menu = {fmt for _, fmt in block["candidate_formats"]}
            for name in block["members"]:
                require(costs[name].keys() | escapes.get(name, {}).keys() == menu,
                        f"{name}: B2 cells differ from the planned menu: {sorted((costs[name].keys() | escapes.get(name, {}).keys()) ^ menu)}")
    zero_visit_prior = _apply_pqx_zero_visit_prior(units, costs, visits, routing_mass, unrouted, spec)
    gated = spec.get("gated", True)
    fused = spec.get("fused_groups", [])
    if fused and "allowed_formats" in spec:  # Prune whole tuples only inside the allowed menu, so pruning stays exact.
        for name in {m for g in fused for m in g["members"]}:
            costs[name] = {f: row for f, row in costs[name].items() if f in spec["allowed_formats"]}
    blocks = pqx_block_options(units, costs, gated=gated, degree=len(resident), phase_ms=spec.get("phase_ms", {"capacity": 0}),
                                compat_profile=compat_profile, must_understand=must_understand, fused_groups=fused,
                                runtime=spec.get("runtime"), serving_target=spec.get("serving_target"),
                                unified_memory=fixed.get("unified_memory"))
    part = {k: spec[k] for k in ("partition", "release_topology") if k in spec}
    if "partition" in part:
        pqx_check_partition(part["partition"], units, len(resident))
    schedule = dict(lane="pqx", byte_scope=PQX_BYTE_SCOPE, units=units, gated=gated, blocks=list(blocks),
                    fixed=fixed, fixed_wire=wire, fixed_resident=resident, token_scope=protocol[0], **part)
    if protocol[1]:
        schedule["decode_always_a16"] = True
    if zero_visit_prior is not None:
        schedule["zero_visit_prior"] = zero_visit_prior
    if escapes:
        schedule["row_collapse_escapes"] = escapes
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
