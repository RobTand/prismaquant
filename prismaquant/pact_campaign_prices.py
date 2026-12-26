"""Bind measured B2, isolated latency, resident storage and actual wire frames to one schedule."""
from collections import defaultdict
from dataclasses import asdict, replace
from fractions import Fraction
from math import isclose, isfinite, prod

from .commingling_receipt import load_commingling_penalties
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, is_sha256hex
from .pact_campaign_io import (
    GATE_ESTIMATOR, wire_health,
    Wave2CRecords, campaign_experts, catalog_roles, cell_attests_launch, pin, pinned_bytes, read_pin, recorded_wave2c, recorded_wave2c_runtime,
    require, require_campaign_runtime, require_plan_serving_image, role_digest, sensitivity_shards_digest, source_model_accounting, write,
)
from .pact_campaign_mixed import pqx_block_options, lookup_prices, campaign_mixed_specs, check_anchor_roles, wire_cells, modeled_frame, modeled_roles_digest, frame_key, require_producer_catalog
from .pact_platform_tiers import allowed_formats_for_tier, resolve_unified_memory
from .pact_checkpoint_files import (
    catalog_stored_blobs, frame_identity, frame_price_identity, require_stored_blobs, sidecar_frame_identity,
)
from .pact_v2_block import BlockOption
from .pact_embedding import (
    EMBEDDING_OWNERS, HOST_BF16_FORMAT, encoded_rank_bytes, host_pinned_modules, is_mcw1_format, is_raw_embedding_format,
    lookup_bytes, module_carry_bytes, reference_format, world_shards,
)
from .pact_campaign_plan import (
    assignment_tag, deployed, format_entry, is_output_head, local_geometry,
    require_launch_geometry, sidecar_formats,
)
from .pact_v2_schedule_builder import BlockTopology, EdgeTopology, ModelTopology, build_physical_schedule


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


def _capture_alphabets(census, manifest, modules, inventory):
    """Bind the keys and stored frame digests to the same module and format on every rank."""
    from .pact_checkpoint_files import reconcile_wire_bytes, role_wire

    size = reconcile_wire_bytes(manifest, census)
    if size:
        inventory.setdefault("alphabet_tables", {}).update(census["alphabet_tables"])
        refs = inventory.setdefault("alphabet_refs", {})
        frames = inventory.setdefault("stored_frames", {})
        for name, info in modules.items():
            label = f"{info['format']}/{name}"
            keys = census["alphabet_refs"].get(name, [])
            digests = {key: census["wire_digests"][key] for key in {role_wire(info, r) for r in info["roles"]}}
            require(all(is_sha256hex(d) for d in digests.values()) and frames.setdefault(label, digests) == digests
                    and refs.setdefault(label, keys) == keys, f"stored frame differs at {label}")
    return size


def _catalog_alphabets(inventory, catalog, directory, label, assignment):
    """A modeled choice can use a table that no reference arm selected."""
    from base64 import b64encode
    from tessera.shared_alphabet import strip_shared_alphabet

    keys = set()
    for unit, fmt in assignment.items():
        if is_raw_embedding_format(fmt):
            continue
        for row in catalog_roles(catalog, fmt, unit):
            key = row.get("shared_alphabet_sha256")
            if key is None:
                continue
            keys.add(key)
            tables = inventory.setdefault("alphabet_tables", {})
            if key not in tables:
                blob = pinned_bytes(directory, dict(path=row["rel_path"], sha256=row["blob_sha256"]))
                stored, actual, table = strip_shared_alphabet(blob)
                require(actual == key and len(stored) == row["stored_blob_bytes"]
                        and bytes_sha256hex(stored) == row["stored_blob_sha256"], "different modeled shared alphabet")
                tables[key] = b64encode(table).decode("ascii")
    if keys:
        require(inventory.setdefault("alphabet_refs", {}).setdefault(label, sorted(keys)) == sorted(keys),
                f"catalog shared alphabet differs for {label}")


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
    """The decoder rates of one lane in an allowed-format list. A raw or MCW1 lookup format has no decoder rate."""
    from .pact_campaign_roles import format_lane
    from .urtq_spec import FAMILY as URTQ_FAMILY
    from .exl3_lane import EXTENDED_FAMILY, FAMILY
    prefix = {FAMILY: "EXL3_", EXTENDED_FAMILY: "EXL3_EXT_", URTQ_FAMILY: "URTQ1_"}.get(family, "TESSERA_")
    return {rate for f in allowed_formats if f.startswith(prefix) and not (family == FAMILY and f.startswith("EXL3_EXT_"))
            and not is_mcw1_format(f)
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


def assemble_pqx_prices(spec, base, output, *, gate_estimator=GATE_ESTIMATOR):
    """The PQX lane: URTQ1, native FP8, BF16 and legacy EXL3 (mul1/RTQ1) rows, all priced by measured B2."""
    from .urtq_spec import is_urtq_format_name, parse_urtq_format_name
    from .pqx_spec import NATIVE_LEAF_FORMATS, pqx_check_partition, parse_exl3_format_name
    from .pact_continuous_surface import measurement_protocol, require_b2_measurement, require_one_weight_delta
    from .pact_v2_binder import (PQX_BYTE_SCOPE, PQX_COMPAT_STRICT, pqx_fixed_bytes, pqx_schedule_policy,
                                 extended_assignment_rate, unit_allows_half_bits)

    compat_profile, must_understand, max_buckets, _ = pqx_schedule_policy(spec)
    tokens = frozenset(must_understand)
    units, costs, protocol, contracts = spec["units"], {}, None, {}
    require(spec.get("q_half_bits", True) or not any(unit_allows_half_bits(u, n, native=True) for n, u in units.items()),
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
            for fmt, row in menu.items():
                rate = (None if fmt in NATIVE_LEAF_FORMATS else parse_urtq_format_name(fmt) if is_urtq_format_name(fmt)
                        else extended_assignment_rate(fmt, compat_profile, tokens).k if fmt.startswith("EXL3_EXT_")
                        else parse_exl3_format_name(fmt))
                native = is_urtq_format_name(fmt)
                if native:
                    require("guard" in row, f"{name}/{fmt}: an URTQ1 price row without its row-collapse verdict")
                guard = row["guard"] if native and row["guard"]["reasons"] else {}
                if msg := wire_health(row):
                    guard = dict(guard, wire_health=msg)
                if guard:
                    escapes.setdefault(name, {})[fmt] = guard
                    continue
                require_b2_measurement(row)
                b2 = row["b2"]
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
    fixed = {k: spec[k] for k in ("fixed_wire", "fixed_resident", "embedding", "ngram", "tables", "unified_memory") if k in spec}
    wire, resident = pqx_fixed_bytes(fixed)
    gated = spec.get("gated", True)
    fused = spec.get("fused_groups", [])
    if fused and "allowed_formats" in spec:  # Prune whole tuples only inside the allowed menu, so pruning stays exact.
        for name in {m for g in fused for m in g["members"]}:
            costs[name] = {f: row for f, row in costs[name].items() if f in spec["allowed_formats"]}
    blocks = pqx_block_options(units, costs, gated=gated, degree=len(resident), phase_ms=spec.get("phase_ms", {"capacity": 0}),
                                compat_profile=compat_profile, must_understand=must_understand, fused_groups=fused,
                                runtime=spec.get("runtime"), serving_target=spec.get("serving_target"))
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
    if spec.get("lane") == "pqx":
        return assemble_pqx_prices(spec, base, output)
    topo_doc = read_pin(base, spec["topology"]) if "topology" in spec else None
    planned = ModelTopology.from_json(topo_doc) if "topology" in spec else None
    pinned = {m: fmt for m, fmt in planned.fixed_wire_manifest.items() if fmt != "PASSTHROUGH"} if planned else {}
    if "allowed_formats" in spec:
        for module, fmt in pinned.items():
            require(fmt in spec["allowed_formats"], f"fixed Tessera frame {module} uses excluded format {fmt}")
    source = pin(base, spec["receipt"])
    scope = read_pin(base, spec["scope"])
    receipt = load_commingling_penalties(source.path, expected_sha256=source.sha256, expected_scope=scope,
                                         evidence_root=source.path.parent)
    degree = receipt.scope.tensor_parallel
    require(scope["tessera_serve_mode"] == "resident"
            and receipt.inventory_basis == "resident_tensors", "prices require a full rank-local resident census")
    ev = receipt.evidence
    def evidence(key):
        ref = ev[key]
        return read_pin(source.path.parent, {"path": ref.path, "sha256": ref.sha256})

    historical = recorded_wave2c(replay_recipe) and spec == (replay_recipe["price"] | {
        k: replay_recipe[k] for k in ("scope", "receipt")})
    table, cells, contract, image = require_campaign_runtime(
        receipt.scope.tessera_commit, receipt.scope.contract_sha256, receipt.scope.serving_source_sha256,
        receipt.scope.runtime_image_digest, image=spec["image"],
        contract_raw=pinned_bytes(base, spec["runtime_contract"]), require_installed=True,
        recorded_runtime=recorded_wave2c_runtime(replay_recipe) if historical else None)
    plan_ref = spec.get("plan_inputs")
    require(historical or plan_ref is not None, "current prices require the Stage 2 plan")
    inputs = read_pin(base, plan_ref) if plan_ref is not None else {}
    if plan_ref is not None:
        require(receipt.scope.profile_sha256 == plan_ref["sha256"], "price plan differs from Stage 2")
    if not historical:
        require_plan_serving_image(inputs, image, contract=contract)
    if planned:
        require(inputs["topology_sha256"] == spec["topology"]["sha256"], "price inputs differ from topology")
    costs, sensitivity_decode_a16, escapes = _cost_table_with_policy(
        spec, base, receipt, replay_recipe=replay_recipe, plan=inputs if plan_ref is not None else None,
    )
    catalog_doc = read_pin(base, spec["catalog"])
    require_price_traces(catalog_doc, receipt)
    if historical:
        require(not sensitivity_decode_a16, "historical Wave 2C prices cannot use decode_always_a16")
    else:
        if "stage1_draw_sha256" in catalog_doc or "sensitivity_shards_sha256" in catalog_doc:
            require(is_sha256hex(catalog_doc.get("sensitivity_shards_sha256"))
                    and catalog_doc["sensitivity_shards_sha256"] == sensitivity_shards_digest(spec["sensitivity"]),
                    "prices differ from joined sensitivity shards")
        if "stage1_inputs" in catalog_doc:
            stage1_inputs = catalog_doc["stage1_inputs"]
            require(isinstance(stage1_inputs, dict), "invalid catalog stage1_inputs")
            if "decode_always_a16" in stage1_inputs:
                catalog_decode_a16 = stage1_inputs["decode_always_a16"]
                require(catalog_decode_a16 is True, "invalid catalog stage1_inputs decode_always_a16")
            else:
                catalog_decode_a16 = False
            require(catalog_decode_a16 == sensitivity_decode_a16,
                    "B2 decode_always_a16 differs from joined catalog")
        elif "stage1_draw_sha256" in catalog_doc or sensitivity_decode_a16:
            require(not sensitivity_decode_a16,
                    "B2 decode_always_a16 differs from joined catalog")
    catalog = Wave2CRecords(catalog_doc) if historical else catalog_doc["catalog"]
    protocol = evidence("protocol")
    if not historical:
        require(ev["protocol"].sha256 == receipt.scope.protocol_sha256,
                "Stage 2 protocol evidence differs from sealed scope")
    tp = degree if historical else price_tp_degree(inputs, receipt.scope, protocol)
    cycles = protocol["trial_isolated_stream_prime_cycles"]
    require(cycles == protocol["census_isolated_stream_prime_cycles"] and int(cycles) > 0, "invalid stream priming")
    trace = evidence(spec["trial_evidence"])
    edges = trace["edges"]
    legacy_order = [edges[0][1], *(e[2] for e in edges)] if edges else []
    order = trace.get("order", legacy_order)
    require(order and [(e[1], e[2]) for e in edges] == list(zip(order, order[1:])),
            "disconnected measured trace")
    require(len(set(order)) == len(order), "repeated block in measured trace")
    specs = campaign_mixed_specs(spec.get("mixed_specs", inputs.get("mixed_specs", {})), planned, order)
    require(not specs or planned, "mixed pricing requires a pinned topology")
    mixed_modules = {order[i] for i in specs}
    if any(k.startswith("served_table.") for k in ev):
        from .pact_continuous_surface import WireCatalog
        from .pact_v2_mixed_domain import table_evidence
        wires = WireCatalog(catalog, pin(base, spec["catalog"]).path.parent,
                            {(u, op.family) for op in receipt.scope.operators.values()
                             if op.structure == "routed_moe" for u in op.role_order})
        for op in receipt.scope.operators.values():
            if op.structure != "routed_moe":
                continue
            for i, (unit, q) in enumerate(zip(op.role_order, op.coordinates, strict=True)):
                for module in op.modules:
                    if ref := ev.get(table_evidence(op, module, i, q)):
                        parts = wires.inspect(unit, op.format_for(q))
                        require(parts and len(parts) == 1 and parts[0][1] == ref.sha256,
                                f"{unit}: served table differs from producer wire")
    emb = inputs.get("embedding")
    dynamic = emb and "formats" in emb
    tier = spec.get("platform_tier", inputs.get("platform_tier"))
    unified = resolve_unified_memory((inputs, spec), tier)
    templates, blobs, catalog_frames = {}, {}, {}
    continuous = spec.get("continuous")
    sharing = spec.get("release_sharing", (continuous or {}).get("release_sharing"))
    continuous_templates, reference_keys = {}, set()
    if continuous is not None:
        from .pact_continuous_campaign import reference_lanes
        reference_keys = {(lane[0], fmt) for lane,fmt in reference_lanes(continuous).items()}
    fixed_frames, alphabets = {}, {}
    directory = pin(base, spec["catalog"]).path.parent
    shared = inputs.get("shared_files", {}).get("payload_bytes", 0)
    names = {k.removeprefix("manifest/") for k in ev if k.startswith("manifest/")}
    wanted = {(arm, rank): f"census/{arm}" + (f"/rank-{rank}" if degree > 1 else "")
              for arm in names for rank in range(degree)}
    require(set(wanted.values()) == {k for k in ev if k.startswith("census/")}, "unpaired rank census evidence")
    rank_wire = defaultdict(dict)
    phases = tuple(receipt.scope.phases)
    wire, members, geometry, structures, proofs, qualified, endpoints = {}, {}, {}, {}, {}, {}, {}
    synchronous = evidence("synchronous_isolated") if "synchronous_isolated" in ev else None
    require(synchronous is not None or degree == 1 and not planned, "missing synchronous isolated draws")
    affine_records = evidence("affine_latency") if "affine_latency" in ev else ()
    affine_cells = {}
    for record in affine_records:
        cell = record["cell"]
        for arm in record["anchors"]:
            key = arm, cell["module"], cell["phase"]
            require(key not in affine_cells, "duplicate affine cell for a measured arm")
            affine_cells[key] = record
    affine_grids = {}
    times, rank_trials, rank_resident = defaultdict(list), defaultdict(list), defaultdict(list)
    rank_backings = [{} for _ in range(degree)]
    head_plan = {"output_head_tensor": "lm_head.weight"} if historical else inputs
    has_shared = False
    stored_blobs = None
    for (arm, rank), census_key in sorted(wanted.items()):
        census = evidence(census_key)
        rank_backings[rank][arm] = _census_backings(census, rank)
        checks = census.get("price_checks")
        if checks is None and launch_agreement is None:
            raise UnrecordedPriceChecks(census_key)
        manifest = evidence(f"manifest/{arm}")
        modules = manifest["modules"] if historical else deployed(inputs, topo_doc, manifest)[0]
        sidecars = sidecar_formats(inputs, modules)
        head = next((name for name, info in modules.items() if is_output_head(info, head_plan)), None)
        require(census["arm"] == arm and census["checkpoint_manifest_sha256"] == ev[f"manifest/{arm}"].sha256
                and census["isolated_stream_prime_cycles"] == cycles
                and set(modules) == set(order) | pinned.keys() | sidecars.keys(), f"manifest or census differs for {arm}")
        export = f"export/{arm}"
        if not historical:
            trials_key = f"trials/{arm}" + (f"/rank-{rank}" if degree > 1 else "")
            require(trials_key in ev, f"missing Stage 2 trials evidence for {arm}")
            records = protocol.get("arms", {}).get(arm, {})
            protocol_trials = records.get("trials")
            require(isinstance(protocol_trials, list) and rank < len(protocol_trials)
                    and protocol_trials[rank].get("sha256") == ev[trials_key].sha256,
                    f"Stage 2 trials evidence differs from sealed protocol for {arm}")
            trials_doc = evidence(trials_key)
            require(trials_doc.get("census_sha256") == ev[census_key].sha256
                    and trials_doc.get("rows")
                    and all(row.get("order") == order for row in trials_doc["rows"]),
                    f"measured trace order differs from Stage 2 trials for {arm}")
            rank_trials[arm].append(trials_doc["rows"])
            rank_resident[arm].append(census["resident_cuda_bytes"])
            if "export_binding" in records:
                if export in ev:
                    require(records["export_binding"]["sha256"] == ev[export].sha256, "protocol differs from export binding")
                elif degree == 1 and "shared_alphabets" in census and "export_binding_sha256" not in census:
                    # Older TP1 receipts kept only the original export pin in the protocol.
                    require("stored_blobs" not in read_pin(base, records["export_binding"]), "census omits export binding")
        if rank == 0:
            producer = evidence(export) if export in ev else {}
            if "stored_blobs" in producer:
                require_producer_catalog(receipt, spec["catalog"])
                if stored_blobs is None:
                    stored_blobs = catalog_stored_blobs(catalog)
                require_stored_blobs(producer, stored_blobs)
        if degree > 1 or "export_binding_sha256" in census or "stored_blobs" in producer:
            require(export in ev and census.get("export_binding_sha256") == ev[export].sha256,
                    "census differs from export binding")
            if rank == 0:
                require(producer["manifest_sha256"] == ev[f"manifest/{arm}"].sha256
                        and producer["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"], "different producer rank frames")
        if degree > 1:
            frames = producer["rank_frames"][rank]
            require(census["rank_frames_sha256"] == codec.sha256(frames) and frames.keys() == modules.keys()
                    and census["rank_wire_bytes"] == {m:sum(f["bytes"] for f in by_key.values())
                                                       for m,by_key in frames.items()}, "different producer rank frames")
        shared_bytes = _capture_alphabets(census, manifest, modules, alphabets)
        has_shared |= bool(shared_bytes)
        arm_formats = {}
        for key, operator in census["operators"].items():
            op = receipt.scope.operators[key]
            module, = op.modules
            formats = op.formats
            fmt = assignment_tag(formats)
            mixed_capture = len(set(formats)) > 1
            require(not mixed_capture or module in mixed_modules, "mixed capture requires a block pricing spec")
            label = f"{fmt}/{module}"
            require(op.rank == rank and key == (f"rank{rank}/{label}" if rank else label)
                    and op == op.parse(dict(operator, launches={p: operator["launches"][p] for p in phases})),
                    f"wrong operator {key}")
            info = modules[module]
            roles = info["roles"] if historical else info["source_roles"]
            units = (tuple(r["tensor"].removesuffix(".weight") for r in roles) if historical
                     else tuple(info["member_order"]))
            choices = dict(zip(units, formats, strict=True))
            require(units == op.role_order, f"operator role order differs at {module}")
            if not historical:
                rows, shape = local_geometry(info, inputs)
                require(tuple(rows) == op.role_rows and shape[1] == op.columns, f"rank geometry differs for {key}")
                info["local_shape"] = shape
                require(info["contract"] == op.activation_contract, f"operator activation contract differs for {key}")
            if not rank and (module, fmt) in reference_keys:
                require(not historical and not mixed_capture, "continuous prices require a captured uniform reference")
                continuous_templates[label] = info
            if module in mixed_modules and rank == 0:
                check_anchor_roles(info, choices, catalog, templates.setdefault(module, info))
            for phase in phases:
                rec = census["launch_records"][phase][module]
                pair = rec["symbol"], rec["decoder"]
                require(pair == op.launches[phase] and rec["state"] == "served" and rec["reason"] is None,
                        f"unserved launch {phase}/{key}")
                existing = qualified.setdefault(key, {})
                if not historical or phase not in existing:
                    shape = receipt.scope.phases[phase]
                    m = shape.batch_size if module == head else shape.M
                    if not historical:
                        require_launch_geometry(module, info, rec, m)
                    if (arm, module, phase) in affine_cells:
                        from .pact_continuous_campaign import captured_rates, uniform_geometry_rates
                        rates = captured_rates(table, receipt.scope, op, rec["platform"], image, {phase:m})
                        rates = uniform_geometry_rates(op, info, rec["platform"], tp, rank % tp, rates)
                        cell_key = codec.sha256(affine_cells[arm,module,phase]["cell"])
                        affine_grids.setdefault(cell_key, rates.copy()).intersection_update(rates)
                    matches = []
                    for rung, role_fmt in dict.fromkeys(zip(op.reference_rungs, formats)):
                        if checks is None:
                            candidate = replace(op, reference_rungs=(rung,) * len(units)) if mixed_capture else op
                            match = launch_agreement(contract, receipt.scope, candidate, phase, role_fmt, rec,
                                                     image, measured=not historical, m=m, cells=cells)
                        else:
                            match = captured_price_check(checks, table, receipt.scope, key, phase, rung, rec, image, m, role_fmt)
                        if not historical:
                            require(match["agreement"]["agrees"] is True and not match["problems"],
                                    f"unqualified measured launch for {key}/{phase}")
                        matches.append(match)
                    match = matches[0] if not mixed_capture else matches[0] | {"role_rung_checks": matches}
                    require(existing.setdefault(phase, match) == match, f"cell qualification differs for {key}/{phase}")
            if not historical:
                scales = census.get("operative_scales", {}).get(module)
                require(operative_scales(info) == scales,
                        f"physical activation scales differ from Stage 2 at {module}")
                identity = frame_identity(info, scales, modeled=mixed_capture)
                measured = proofs.setdefault(label, identity.copy())
                require(all(measured[k] == v for k,v in identity.items()), "same frame has different producer roles or activation scales")
            for unit, role in zip(units, roles, strict=True):
                records = catalog_roles(catalog, choices[unit], unit)
                require(role["cached_blob_sha256"] == role_digest([r["blob_sha256"] for r in records]),
                        f"exported and cached roles differ for {unit}/{fmt}")
            if not historical and shared_bytes:
                _catalog_alphabets(alphabets, catalog, directory, label, choices)
            if module in pinned:
                frame = info["container_bytes"]
                require(fmt == pinned[module] and frame > 0 and census["wire_container_bytes"][module] == frame
                        and fixed_frames.setdefault(module, frame) == frame, f"fixed frame differs for {key}")
                local = frame if degree == 1 else census["rank_wire_bytes"][module]
                require(local > 0 and rank_wire[label].setdefault(rank, local) == local, "fixed local wire differs")
                continue
            if not historical:
                bind_static_costs(info, units, costs, catalog_doc.get("input_scales"), scales, assignment=choices)
            require(members.setdefault(module, units) == units, f"arm role orders differ at {module}")
            structures[module] = op.structure
            projected = defaultdict(int)
            for unit, role in zip(units, roles, strict=True):
                entry = costs[unit][choices[unit]]
                cached = catalog_roles(catalog, choices[unit], unit)
                shape = role["rows"], role["cols"]
                require(list(shape) == entry["shape"] and geometry.setdefault(unit, shape) == shape
                        and (info["role_formats"][unit] if not historical else op.candidate(role["q256"])) == choices[unit]
                        and isfinite(entry["b2"]) and entry["b2"] >= 0
                        and entry["wire_sha256"] == role_digest([r["source_wire_sha256"] for r in cached]),
                        f"cost or wire differs for {unit}/{fmt}")
                if op.structure == "routed_moe":
                    projected[role["role"]] += role["blob_bytes"]
            frame = info["container_bytes"]
            require(frame > 0 and frame == census["wire_container_bytes"][module]
                    and (mixed_capture or frame == wire.setdefault((module, fmt), frame))
                    and (not projected or sum(projected.values()) == frame), f"wire frame differs for {key}")
            local_bytes = frame if degree == 1 else census["rank_wire_bytes"][module]
            require(type(local_bytes) is int and local_bytes > 0
                    and rank_wire[label].setdefault(rank, local_bytes) == local_bytes, "rank-local wire differs")
            proofs.setdefault(label, {}).update(container_bytes=frame, projections=dict(projected))
            for phase in phases:
                if (rank == 0 or module in mixed_modules) and census["placement"]["layout"] != "alternating":
                    ms = synchronous[arm][phase][module] if synchronous is not None else census["isolated"][phase][module]["mean_ms"]
                    value = Fraction(str(ms))
                    require(value > 0, f"invalid isolated time {phase}/{key}")
                    times[phase, key].append(value)
            arm_formats[module] = fmt
        require(set(arm_formats) == set(order), f"incomplete arm {arm}")
        owners = [(k, m) for k, op in census["operators"].items() for m in op["modules"]]
        stock_op = "stock" if not rank else f"rank{rank}/stock"
        require(tuple(census["fixed_modules"]) == receipt.scope.operators[stock_op].modules, "wrong stock modules")
        owners.extend((stock_op, m) for m in census["fixed_modules"])
        live = receipt.resident_bytes_by_rank(phase=phases[0], selected=owners)
        extra_wire = 0
        for module in sidecars:
            # No operator measures a sidecar. Bind the identity and the bytes of its frame to each later arm.
            info = modules[module]
            label, frame = f"{info['format']}/{module}", info["container_bytes"]
            proof = sidecar_frame_identity(info, census.get("wire_digests", {}))
            local = frame if degree == 1 else census["rank_wire_bytes"][module]
            require(frame > 0 and census["wire_container_bytes"][module] == frame and all(proof["wire_digests"].values())
                    and proofs.setdefault(label, proof) == proof
                    and local > 0 and rank_wire[label].setdefault(rank, local) == local,
                    f"sidecar frame differs for {arm}/{module}")
            extra_wire += frame
        if emb:
            fmt = reference_format(emb)
            emb_info = modules.get(emb["owner"])
            # An MCW1 kind 1 reference holds the carries that its manifest states; Stage 0 only estimated them.
            carry = module_carry_bytes(emb_info) if emb_info else None
            expected_ranks = encoded_rank_bytes(emb, fmt, carry)
            require(emb_info.get("format") == fmt if emb_info else is_raw_embedding_format(fmt),
                    f"wrong reference embedding for {arm}")
            require(manifest.get("host_pinned_modules", {}) == (
                    host_pinned_modules(emb["tensor"], emb["shape"], tp) if fmt == HOST_BF16_FORMAT else {}),
                    f"host-pinned embedding differs from plan for {arm}")
            if emb_info:
                whole, = lookup_bytes(fmt, emb["shape"], 1, carry_blob_bytes_by_rank=carry and [sum(carry)])
                fitted = manifest["totals"].get("per_rank", {}).get("tp_size")
                require(emb_info.get("resident_bytes_resident_mode") == whole and fitted in (1, tp)
                        and emb_info.get("resident_bytes_by_rank") == (expected_ranks if fitted == tp else [whole]),
                        f"embedding resident bytes differ from plan for {arm}")
            emb_modules = {emb["runtime_module"], emb["runtime_module"] + ".gather"}
            measured_emb = receipt.resident_bytes_by_rank(
                phase=phases[0],
                selected=[(stock_op, m) for m in census["fixed_modules"] if m in emb_modules],
            )[rank]
            expected = world_shards(expected_ranks, degree)[rank]
            require(measured_emb == expected,
                    f"Stage 2 census embedding resident bytes {measured_emb} differ from EmbeddingShard {expected} for {arm}")
        total = sum(fixed_frames.values()) + extra_wire + sum(proofs[f"{fmt}/{module}"]["container_bytes"] for module, fmt in arm_formats.items())
        require(total + shared_bytes == manifest["totals"]["on_disk_bytes"] and live[rank] == census["resident_cuda_bytes"],
                f"wire or resident totals differ for {arm}")
        if census["placement"]["layout"] == "uniform":
            # The endpoint uses the wire basis of the schedule: the block and pinned frames, without the sidecars.
            from .pact_checkpoint_files import alphabet_record
            endpoint = endpoints.setdefault(arm, dict(format_by_block=arm_formats, wire_bytes=total - extra_wire,
                                                      **alphabet_record(manifest),
                                                      resident_by_rank=[0] * degree))
            require(endpoint["format_by_block"] == arm_formats, "rank assignments differ")
            endpoint["resident_by_rank"][rank] = live[rank]

    _check_resident_inventory(receipt, rank_backings)
    # Replay the sealed rank trials, so a resigned synchronous_isolated price cannot reach the solver.
    require(synchronous is None or historical or codec.encoded(synchronous) == codec.encoded(
            {arm: slowest_rank_isolated(rows, phases) for arm, rows in rank_trials.items()}),
            "synchronous isolated draws differ from the Stage 2 rank trials")
    if not historical and degree > tp:
        arms = protocol["parallelism"].get("arms") or {}
        require(arms.keys() == rank_resident.keys() and all(codec.encoded(arms[arm].get("resident_by_rank"))
                                                            == codec.encoded(rows) for arm, rows in rank_resident.items()),
                "price parallelism arms differ from Stage 2")
    if dynamic:
        geometry[emb["owner"]] = emb["shape"]
    require(costs.keys() == geometry.keys(), "B2 and producer unit rosters differ")
    stock = [(key, module) for key, op in receipt.scope.operators.items() if op.family == "stock" for module in op.modules]
    fixed_owners = stock + [(key, module) for key, op in receipt.scope.operators.items()
                            for module in op.modules if module in pinned and op.family != "stock"
                            and len(set(op.coordinates)) == 1 and pinned[module] == op.formats[0]]
    live_fixed = receipt.resident_bytes_by_rank(phase=phases[0], selected=fixed_owners)
    excluded = {(unit, fmt) for unit, row in escapes.items() for fmt in row}
    blocks, losses = [], defaultdict(dict)
    planned_blocks = {b.module: b for b in planned.blocks} if planned else {}
    if planned:
        require(set(planned_blocks) == set(order), "probe trace differs from planned modules")
    for module in order:
        formats = ([fmt for _, fmt in planned_blocks[module].candidate_formats] if planned
                   else spec["candidate_formats"][structures[module]])
        if continuous is not None and "adaptive" in continuous:
            formats = [fmt for owner, fmt in wire if owner == module and
                       all("b2" in costs[u].get(fmt, {}) for u in members[module])]
            require(formats, f"{module}: Stage 3 needs a complete measured reference")
        if excluded and module not in mixed_modules:
            failed = {fmt for fmt in formats if any((u, fmt) in excluded for u in members[module])}
            for fmt in failed:
                wire.pop((module, fmt), None)
            formats = [f for f in formats if f not in failed]
            require(formats, f"{module}: every candidate format failed wire_health")
        for fmt in formats:
            for unit in members[module]:
                losses[unit][fmt] = costs[unit][fmt]["b2"]
        blocks.append(BlockTopology(0, module, module, members[module], module, module,
                                    candidate_formats=tuple((fmt, fmt) for fmt in formats)))
    topology = ModelTopology(tuple(blocks), tuple(EdgeTopology(e[0], i, i+1) for i,e in enumerate(edges)), fixed_resident=live_fixed)
    if planned:
        ordered = tuple(planned_blocks[module] for module in order)
        if continuous is not None and "adaptive" in continuous:
            ordered = tuple(replace(b, candidate_formats=a.candidate_formats) for b, a in zip(ordered, blocks, strict=True))
        elif excluded:
            ordered = tuple(replace(b, candidate_formats=tuple((tag, f) for tag, f in b.candidate_formats
                                                               if f in losses[b.members[0]])) for b in ordered)
        require(all(tuple(b.members) == members[b.module] for b in ordered), "producer role order differs from plan")
        require(all(b.group_name and "->" not in b.group_name for b in ordered),
                "invalid topology group_name containing edge delimiter")
        expected_edges = tuple(
            EdgeTopology(f"{left.group_name}->{right.group_name}", i, i + 1)
            for i, (left, right) in enumerate(zip(ordered, ordered[1:]))
        )
        require(topology.edges == expected_edges, "measured trace edge classes differ from planned topology")
        topology = replace(planned, blocks=ordered, edges=expected_edges, fixed_resident=live_fixed)
        wire.update({(m, pinned[m]): n for m, n in fixed_frames.items()})
    if specs:
        if degree > 1:
            require_producer_catalog(receipt, spec["catalog"])
        ordered = list(topology.blocks)
        for i, requested in specs.items():
            block = ordered[i]
            module = block.module
            info = templates[module]
            ordered[i], cells_by_unit, headers = wire_cells(module, info, block, requested, catalog, costs, wire, blobs,
                directory=pin(base, spec["catalog"]).path.parent, degree=degree, anchor_ranks=rank_wire)
            catalog_frames[module] = cells_by_unit, headers, info["source_module"]
        topology = replace(topology, blocks=tuple(ordered))
    if "role_blob_bytes" in spec:
        declared = {(unit, fmt): n for unit, values in spec["role_blob_bytes"].items() for fmt, n in values.items()}
        require(declared == blobs, "declared role blob bytes differ from producer catalog")
    # The schedule charges each synchronous operator once, at its slowest rank.
    isolated = {k:sum(values) / len(values) for k,values in times.items()}
    for key, value in isolated.items():
        module = receipt.scope.operators[key[1]].modules[0]
        if module in mixed_modules or (key[0], ((key[1], module),)) in receipt.measured_tuples:
            isolated[key] = Fraction(round(value * receipt.ticks_per_ms), receipt.ticks_per_ms)
    priced = build_physical_schedule(topology, receipt, losses, wire,
        {k: str(v) for k, v in isolated.items()}, byte_scope="tsrfuse1_quantizable_container_bytes",
        expected_scope_digest=receipt.scope_digest, mixed_specs=specs, role_blob_bytes=blobs,
        preserve_sharing_keys=sharing is not None, excluded_cells=excluded)
    accounting = dict(source_model_accounting(inputs), fixed_source_bytes=inputs.get("fixed_source_bytes")) if inputs else {}
    affine_rows = []
    if affine_records:
        from .pact_stage2_affine import replay_affine_prices
        affine_rows = replay_affine_prices(affine_records, receipt, evidence, synchronous, affine_grids)
        accounting["affine_latency"] = affine_rows
    raw_schedule = priced.raw_bytes
    if sensitivity_decode_a16:
        priced.schedule["decode_always_a16"] = True
        accounting["decode_always_a16"] = True
        raw_schedule = codec.encoded(priced.schedule)
    all_fixed_owners = fixed_owners
    if dynamic:
        name, fmt = emb["owner"], reference_format(emb)
        lookup, slots, options, frames = lookup_prices(emb, receipt, costs, catalog, unified)
        label = f"{fmt}/{name}"
        reference = world_shards(encoded_rank_bytes(emb, fmt, proofs.get(label, {}).get("carry_blob_bytes_by_rank")), degree)
        if not is_raw_embedding_format(fmt):
            require(dict(proofs[label], lookup_resident=list(reference)) == frames[label],
                    "captured embedding differs from Stage 1")
        for endpoint in endpoints.values():
            endpoint["format_by_block"][name] = fmt
            endpoint["wire_bytes"] += frames[label]["container_bytes"]
        proofs.update(frames)
        for key, frame in frames.items():
            rank_wire[key] = dict.fromkeys(range(degree), frame["container_bytes"])
            if not historical and has_shared:
                _catalog_alphabets(alphabets, catalog, directory, key, {name: key.split("/", 1)[0]})
        fixed_owners = [o for o in fixed_owners if o not in slots]
        floor = receipt.resident_bytes_by_rank(phase=phases[0], selected=fixed_owners)
        require(tuple(a + b for a, b in zip(floor, reference, strict=True)) == live_fixed,
                "embedding does not reconcile to the fixed floor")
        priced.schedule.update(embedding=lookup, fixed_resident=floor, fixed_owners=fixed_owners)
        if "host_resident_bytes_by_rank" in lookup:
            accounting["embed_host_bytes_by_rank"] = lookup["host_resident_bytes_by_rank"]
        priced.schedule["blocks"].append([asdict(o) for o in options])
        raw_schedule = codec.encoded(priced.schedule)
    for menu in priced.schedule["blocks"]:
        require(menu, "every candidate format failed wire_health")
        require(not excluded or all(excluded.isdisjoint(o["assignment"].items()) for o in menu),
                "schedule assigns a cell that failed wire_health")
    if escapes:
        priced.schedule["wire_health_escapes"] = escapes
        raw_schedule = codec.encoded(priced.schedule)
    allowed = spec.get("allowed_formats")
    if allowed is not None and continuous is not None and "adaptive" in continuous:
        captured = {fmt for menu in priced.schedule["blocks"] for row in menu for fmt in row["assignment"].values()}
        allowed = [fmt for fmt in allowed if fmt in captured or fmt in pinned.values()]
    if any("unified_memory" in doc for doc in (inputs, spec)):  # Undeclared prices keep their earlier bytes.
        accounting["unified_memory"] = unified
    if tier is not None:
        require(set(pinned.values()) <= set(allowed_formats_for_tier(tier, pinned.values())),
                f"platform tier {tier} excludes a fixed frame")
        universe = sorted({fmt for menu in priced.schedule["blocks"] for o in menu for fmt in o["assignment"].values()}
                          | set(pinned.values()))
        if allowed is not None:
            subset_priced_schedule(priced.schedule, allowed, fixed_formats=pinned.values())
        allowed = list(allowed_formats_for_tier(tier, universe if allowed is None else allowed))
        accounting["platform_tier"] = tier
    selected_schedule = priced.schedule
    if allowed is not None:
        selected_schedule = subset_priced_schedule(priced.schedule, allowed, fixed_formats=pinned.values())
        raw_schedule = codec.encoded(selected_schedule)
        accounting["allowed_formats"] = allowed
    censuses = {}
    for i in specs:
        from .pact_v2_mixed_domain import UniformCensuses, modeled_use
        module = topology.blocks[i].module
        member_order = members[module]
        for row in priced.schedule["blocks"][i]:
            if row["time_source"] == "isolated":
                continue
            option = BlockOption.from_json(row)
            label = frame_key(module, member_order, option.assignment)
            frame, local = modeled_frame(option, member_order, *catalog_frames[module], degree,
                                         default_k=inputs.get("scale_group_k") or 16)
            references, launches = [], {}
            for use in option.operators:
                key = use.operator
                op = receipt.scope.operators[key]
                reference = key.removeprefix(f"rank{op.rank}/")
                scales = proofs[reference]["operative_scales"]
                require(frame.setdefault("operative_scales", scales) == scales, "modeled activation scales differ")
                if op.rank == 0:
                    bind_static_costs(templates[module], member_order, costs, catalog_doc.get("input_scales"),
                                      scales, assignment=option.assignment)
                if use not in censuses:
                    censuses[use] = UniformCensuses(receipt, use)
                rates = [op.rung(row["q256"], row.get("scale_group_k"))
                         for row in map(format_entry, map(option.assignment.__getitem__, use.members))]
                size, lanes = modeled_use(censuses[use], rates, option.time_source, phases, use)
                require(option.resident_bytes[op.rank] == size, "modeled census differs from schedule")
                references.append(key)
                launches[key] = {p: lanes[p][1] if p in lanes else op.launches[p] for p in phases}
            frame.update(reference_operators=references, launches=launches, resident_by_rank=option.resident_bytes)
            if label in proofs:
                require(all(frame.get(k) == v for k, v in proofs[label].items())
                        and list(local) == [rank_wire[label][r] for r in range(degree)],
                        "modeled frame differs from exact capture")
            if not historical and has_shared:
                _catalog_alphabets(alphabets, catalog, directory, label, option.assignment)
            proofs[label] = frame
            rank_wire[label] = dict(enumerate(local))
    if continuous is not None:
        from .pact_continuous_campaign import captured_rates, continuous_proposals
        for module, fmt in reference_keys:
            require(all(v["platform"] == continuous["platform"] for v in qualified[f"{fmt}/{module}"].values()),
                    f"continuous platform differs from measured cell at {module}")
        if any(len(members[name]) > 1 for name in continuous["reference_formats"]):
            require(contract["fused_module"]["fields"]["q256"] == "per_member",
                    "runtime requires shared rates within a fused block")
        coverage = {}
        for name, fmt in reference_keys:
            op = receipt.scope.operators[f"{fmt}/{name}"]
            sizes = {phase: shape.batch_size if name == head else shape.M for phase, shape in receipt.scope.phases.items()}
            key = f"{fmt}/{name}"
            coverage[key] = captured_rates(table, receipt.scope, op, continuous["platform"], image, sizes)
            if tier is not None:
                permitted = set(allowed_formats_for_tier(tier, [op.candidate(q) for q in coverage[key]]))
                coverage[key] = {q for q in coverage[key] if op.candidate(q) in permitted}
            if "allowed_formats" in spec:
                coverage[key].intersection_update(allowed_decoder_rates(spec["allowed_formats"], op.family,
                                                                        op.activation_contract))
        draw = fit_capture = None
        if "adaptive" in continuous:
            require(planned, "adaptive prices require a pinned topology")
            draw = catalog_doc.get("stage1_draw_sha256")
            if draw is not None:
                require(catalog_doc["sensitivity_shards_sha256"] == sensitivity_shards_digest(spec["sensitivity"]),
                        "adaptive prices differ from joined sensitivity shards")
            else:
                first = read_pin(base, spec["sensitivity"][0])
                draw = codec.sha256([first[k] for k in ("fit_ids_sha256", "k_probes", "seed_base", "weights_sha256",
                                                        "routing_traces_sha256", "components", "probe_distribution",
                                                        "temperature", "seq_len", "total_seqs")]
                                    + ([["sequence_batch", first["sequence_batch"]]] if "sequence_batch" in first else [])
                                    + ([["decode_always_a16", True]] if first.get("decode_always_a16") is True else []))
            adaptive = dict(continuous["adaptive"])
            require(is_sha256hex(draw), "invalid Stage 1 fit identity")
            adaptive["candidate_formats"] = {n: [f for _, f in b.candidate_formats
                                                 if "allowed_formats" not in spec or f in spec["allowed_formats"]]
                                             for n, b in planned_blocks.items()}
            if adaptive.get("features") or adaptive.get("pilot"):
                stage1 = catalog_doc.get("stage1_inputs", {})
                require(stage1.get("plan_inputs", {}).get("sha256") == receipt.scope.profile_sha256
                        and stage1.get("fit_ids", {}).get("sha256") == ev["fit_ids"].sha256
                        and stage1.get("routing_traces", {}).get("sha256") == receipt.scope.routing_trace_sha256
                        and all(stage1.get(k) == catalog_doc.get(k) for k in ("source_files", "hessian_reference", "hout_diags")),
                        "adaptive fit capture differs from Stage 1")
                fit_capture = inputs, stage1, base
            continuous = continuous | {"adaptive": adaptive, "release_sharing": sharing}
        # Refinement proposes only decoder rates. It uses the captured reference lookup.
        decoder_schedule = selected_schedule
        if dynamic:
            decoder_schedule = dict(selected_schedule, blocks=selected_schedule["blocks"][:-1],
                                    fixed_resident=live_fixed, fixed_owners=all_fixed_owners)
            del decoder_schedule["embedding"]
        report = continuous_proposals(continuous, continuous_templates, members, costs, receipt, decoder_schedule,
                                      catalog, affine_rows, serving_rates=coverage,
                                      blob_directory=pin(base, spec["catalog"]).path.parent, fit_capture=fit_capture,
                                      layer_indices={n: b.layer_index for n, b in planned_blocks.items()}, fit_identity=draw)
        if "adaptive" in continuous:
            from .pact_campaign_plan import refinement_domain
            if report["acquisition"]["sharing_pending"]:
                accounting["release_sharing_pending"] = True
            previous = refinement_domain(spec, base, topo_doc, plan=inputs, serving_image=image)
            realized = {}
            for rows in decoder_schedule["blocks"]:
                module = rows[0]["operators"][0]["module"]
                seed = {f for _, f in planned_blocks[module].candidate_formats}
                realized[module] = sorted({f for row in rows for f in row["assignment"].values()})
                extra = set(realized[module]) - seed
                for unit in members[module]:
                    require(extra <= set(report["qualified_formats"][unit]) and
                            (not previous or extra <= set(previous[unit])), f"unqualified refinement at {unit}")
            accounting["adaptive_formats"] = realized
            report.update(realized_formats=realized, plan_inputs_sha256=plan_ref["sha256"], topology_sha256=inputs["topology_sha256"],
                          serving_image=image, contract_sha256=receipt.scope.contract_sha256)
        accounting["continuous_proposals"] = write(output, "continuous_proposals.json", codec.encoded(report))
    if dynamic:
        members[emb["owner"]] = (emb["owner"],)
    if sharing is not None:
        from .pact_release_schedule import require_block_local_backings, share_releases
        require_block_local_backings(({o.module for o in r.owners} for r in receipt.resident_inventory), members)
        if not accounting.get("release_sharing_pending"):
            report = share_releases(sharing, selected_schedule, catalog, inputs, members=members, frames=proofs)
            accounting["release_sharing"] = write(output, "release_sharing.json", codec.encoded(report))
    accounting.update(alphabets)
    schedule = write(output, "schedule.json", raw_schedule)
    write(output, "prices.json", codec.encoded(dict(schedule=schedule, scope_digest=receipt.scope_digest,
        inputs=spec, input_directory=str(base), fixed_frames=fixed_frames, shared_bf16_bytes=shared, quantizable_params=sum(prod(s) for s in geometry.values()), uniform_endpoints=endpoints,
        cell_launch_agreement=qualified, frames=proofs, rank_wire_bytes=rank_wire, members=members,
        stock=fixed_owners, decode_once=scope["tessera_e4m3_decode_once"], **accounting)))
