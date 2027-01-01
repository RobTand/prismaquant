"""PACT over a PQX campaign. Joint allocation across routed experts and dense units.

PACT controls every admitted unit from measured B2 sensitivity; no dense rate is hard-locked. A ``pact-cap`` or ``pact-<bytes>``
arm combines routed curves with dense and lookup options under each rank cap. Affine prices use exact DP.
Large non-affine menus report a bound on the loss gap. A ``tier-<q256>`` arm fixes a target routed mean on each rank via
``solve_owner_tiers`` and lets ``solve_pact_v2`` optimize dense units within the remaining cap. A ``uniform-<q256>`` arm is a
control, and a repaired one is a separate arm that the spec asks for. An arm that selects an escaped cell, or that does not fit,
is recorded and has no result. Prices come only from a pool that a pinned decision record approves (``pqx_b2_pool``). A topology
with a measured memory envelope in the model profile takes its reserve and runtime buffers from there. ``planned_arms`` derives
all of this from the pinned inputs, so the exporter can derive it again and trust no claim of the summary."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import partial
import math
from pathlib import Path

from .digests import DIRECT_ASCII_STRICT as codec
from .io_engine import ordered_process_map
from .model_profiles import detect_profile
from .pact_campaign_io import campaign_json, pin, pinned_bytes, read_pin, require, write
from .pact_campaign_prices import SparseReleaseCosts, assemble_pqx_prices, verify_pqx_routing_prior
from .pact_exact_v2 import solve_additive_blocks, solve_pact_v2
from .pact_routed_tiered_dp import (
    DEFAULT_ROUTING_PRIOR_BETA, ROUTING_EVIDENCE_KIND, ROUTING_PRIOR_SCHEMA, ROUTING_PRIOR_SOURCE,
    TieredDPConfig, _tier_slots, build_owner_tier_tables, pooled_objective, solve_owner_tiers, tier_table,
)
from .pact_v2_binder import WorkloadCaps, decode_workload, replay_pareto_v2, solve_and_publish_v2
from .pact_v2_cli import replay_proposal_bytes
from .pqx_b2_pool import POOL_GATE_ESTIMATOR, pool_prices
from .pqx_b2_receipts import _VerifiedSparseCost
from .pqx_sparse_costs import sparse_release_costs
from .pqx_schedule import PQX_RUNTIME, _mixed_native_layers, moe_plan_table, pqx_schedule_info, schedule_identity, urtq1_moe_plan_tables
from .pqx_spec import EMBEDDING_LOOKUP_OWNERS, HOST_BF16_FORMAT, LOOKUP_STRUCTURES, pqx_lookup_bytes, pqx_owner_ranks
from .pqx_topology import TOPOLOGIES, check_roster, v1_cache_bytes
from .urtq_names import MXL1_TOKEN, allows_v11, format_mxl1_name, format_urtq_name, is_mxl1_format_name

SUMMARY_SCHEMA = "prismaquant.pqx_tiered_frontier.v2"
_MEMORY = {"mem_available_bytes", "admission_limit_bytes", "context_tokens", "sequences", "kv_cache_bytes"}
_PRICING = ("runtime", "routing_prior_beta", "flip_mu")
_FIELDS = {"lane", "plan_inputs", "topology", "b2_pool", "tier_rungs", "min_rung_q256", "target_rungs", "target_resident_bytes",
           "uniform_rungs", "uniform_repair_next_rung",
           "reserve_bytes", "max_model_len", "free_floor_bytes", "workers", *_PRICING, *_MEMORY}


def _format(rung, schedule):
    rate = rung // 256 if rung % 256 == 0 else rung / 256
    if "codec_family" in schedule:
        family = schedule["codec_family"].get(str(rung))
        require(MXL1_TOKEN in schedule.get("must_understand", ()) and family in ("URTQ1", "MXL1"),
                f"invalid codec family for R{rung}")
        if family == "MXL1":
            return format_mxl1_name(rate)
    return format_urtq_name(rate, allow_v11=allows_v11(schedule))


def _joint_arm_name(target):
    return "pact-cap" if target == "cap" else f"pact-{target}"


def _arm_caps(name, resident_caps):
    if name == "pact-cap" or not name.startswith("pact-"):
        return tuple(resident_caps)
    cap = int(name.removeprefix("pact-"))
    return (cap,) * len(resident_caps)


def free_floor(spec, topology, memory):
    floor = spec.get("free_floor_bytes", memory["free_floor_bytes"])
    if floor != memory["free_floor_bytes"]:
        require(topology == "tp1" and all(spec.get(k) == v for k, v in memory["tp1_experiment"].items())
                and not spec.get("target_rungs") and not spec.get("uniform_rungs"),
                "only the TP1 109 GB experiment can change free_floor_bytes")
    require(type(floor) is int and floor > 0, "free_floor_bytes must be a positive integer")
    return floor


def rank_budget(spec, plan, memory):
    """``(weight cap of each rank, bytes outside the weights of each rank, envelope row)``.

    A host gives the memory that it has available before the start, less the free floor and within a tighter admission limit. The KV cache and the reserve
    come off once. ``kv_cache_bytes`` is the cache that the engine is told to allocate on each rank, and holds at least the requests of the spec. A topology with a measured
    envelope takes the reserve from its row, the first one that holds the context: it is the measured one, which leaves the KV cache out and includes the
    MoE workspace, and the runtime buffers of vLLM are weights that no plan holds. Any other topology states its reserve."""
    topology, given = plan["release_topology"], {k: spec[k] for k in (*_MEMORY, "reserve_bytes", "max_model_len") if k in spec}
    require(_MEMORY <= given.keys() and all(type(n) is int and n > 0 for n in given.values()),
            f"a PQX budget needs positive integers for {sorted(_MEMORY)}: {given}")
    limit = min(given["mem_available_bytes"] - free_floor(spec, topology, memory), given["admission_limit_bytes"])
    envelope = memory["envelopes"].get(topology)
    context = given.get("max_model_len", given["context_tokens"])
    require(context >= given["context_tokens"], "max_model_len is shorter than the context claim")
    sequences, kv, row = given["sequences"], given["kv_cache_bytes"], None
    require(("reserve_bytes" in given) != bool(envelope), f"{topology}: a measured envelope sets the reserve, and any other topology must state it")
    pages = memory["v1_pages"] if topology in ("tp1", "tp2") else None
    if pages:
        need = v1_cache_bytes(pages, context, sequences)
    else:
        need = max(context * token + sequences * window for token, window in zip(
            plan["kv"]["bytes_per_context_token"], plan["kv"]["window_bytes_per_sequence"], strict=True))
    if envelope:
        row = next((r for r in envelope["contexts"] if r["tokens"] >= context), None)
        require(row is not None and sequences == envelope["sequences"], f"{topology}: {sequences} sequences of {context} tokens are outside the measured envelope")
        reserve = row["reserve_bytes"] + envelope["runtime_buffer_bytes"]
    else:
        reserve = given["reserve_bytes"]
        if topology == "tp2":
            projection = memory["tp2_projection"]
            require(context <= projection["max_context_tokens"], "tp2: no reserve floor for this context")
            floor = projection["reserve_floor_bytes"]
            require(not spec.get("runtime") or reserve >= floor, f"tp2: reserve_bytes must be at least {floor} per rank")
    require(kv >= need, f"{topology}: a KV cache of {kv} B does not hold {sequences} sequences of {context} tokens, which need {need} B")
    if pages:
        require(kv % pages["block_bytes"] == 0, f"{topology}: kv_cache_bytes must contain whole V1 blocks")
    outside = [kv + reserve] * TOPOLOGIES[topology][0]
    caps = tuple(limit - n for n in outside)
    require(min(caps) > 0, f"no weight bytes remain on a rank: {caps}")
    return caps, outside, row


def engine_settings(topology, memory):
    engine = memory["engine"]
    return engine | dict(gpu_memory_utilization=engine["gpu_memory_utilization"][topology])


def deployment(spec, topology, memory):
    """``{env, args}`` of ``vllm serve`` for the memory settings that the budget charges, and for the ranks of the topology."""
    (ranks, degree), engine = TOPOLOGIES[topology], engine_settings(topology, memory)
    args = {"--max-model-len": spec.get("max_model_len", spec["context_tokens"]), "--max-num-seqs": spec["sequences"], "--max-num-batched-tokens": engine["max_num_batched_tokens"],
            "--kv-cache-memory-bytes": spec["kv_cache_bytes"], "--gpu-memory-utilization": engine["gpu_memory_utilization"]}
    args |= ({"--tensor-parallel-size": degree} if degree > 1 else {}) | ({"--pipeline-parallel-size": ranks // degree} if ranks > degree else {})
    return dict(env=dict(PYTORCH_CUDA_ALLOC_CONF=engine["allocator"]),
                args=["--enforce-eager", "--no-enable-prefix-caching", *(str(x) for pair in args.items() for x in pair), *(["--enable-expert-parallel"] if topology == "ep2" else [])])


def check_rungs(rungs, row, topology):
    """An envelope row has the highest routed mean of a release, and at most one mean above it, for a control only."""
    if row is not None:
        bad = sorted(q for q in rungs if q > row["max_routed_q256"] and q != row.get("control_q256"))
        require(not bad, f"{topology}: routed means {bad} are outside the envelope at {row['tokens']} tokens")


def arm_use(name, mean_q256, row, *, experimental, runtime):
    """What an arm is for, from its kind and the policy alone. Only a ``release`` exports without a word. Without the bytes of the pinned runtime an arm is an
    ``estimate``, which never exports, and a lookup-component plan is an ``experiment``."""
    if not runtime:
        return "estimate"
    if experimental:
        return "experiment"
    if name.startswith("pact-"):
        return "release"
    return "release" if name.startswith("tier-") and (row is None or mean_q256 <= row["max_routed_q256"]) else "control"


def _campaign_costs(spec, base, plan):
    # The decision pins the whole plan. Only decoder units have URTQ1 renders in the pool.
    lookups = {n for n, u in plan["units"].items() if u["structure"] in LOOKUP_STRUCTURES}
    decoder = {n: u for n, u in plan["units"].items() if n not in lookups}
    require(lookups.isdisjoint(plan["source_keys"]) and lookups.isdisjoint(plan["expert_units"]),
            "lookup also declared in the decoder pool")
    fixed_sources = plan.get("fixed_source_bytes", {})
    embed_owners = {f"{owner}.weight" for owner in EMBEDDING_LOOKUP_OWNERS} | set(EMBEDDING_LOOKUP_OWNERS)
    for n in lookups:
        require(not any(k == n or k.startswith(f"{n}.") for k in fixed_sources),
                f"{n}: duplicate fixed lookup in fixed_source_bytes")
        if plan["units"][n]["structure"] == "embed_tokens":
            require(not any(k in embed_owners or k.endswith(".embed_tokens.weight") for k in fixed_sources),
                    f"{n}: duplicate fixed embedding in fixed_source_bytes")
    expected_params = sum(u["in_features"] * u["out_features"] for u in plan["units"].values() if not u.get("tied"))
    require(plan.get("quantizable_params") == expected_params,
            f"quantizable_params {plan.get('quantizable_params')} differs from untied scheduled units {expected_params}")
    costs = pool_prices(base, spec["b2_pool"], plan | dict(units=decoder), spec["plan_inputs"]["sha256"], spec.get("workers"))
    if isinstance(costs, _VerifiedSparseCost):
        costs = sparse_release_costs(costs, spec)
    if lookups or "lookup_prices" in plan:
        lookup = plan.get("lookup_prices", {})
        require(lookups and lookup.get("per_unit", {}).keys() == lookups
                and lookup.get("fit_ids_sha256") == costs["fit_ids_sha256"]
                and lookup.get("completion_mask_sha256") == costs["completion_mask_sha256"],
                "lookup prices differ from the planned units, draw or completion mask")
        costs["per_unit"].update(lookup["per_unit"])
    return costs


def price_campaign(spec, base, output, plan):
    """``(pin of prices.json, schedule)``. The output gets the topology and the costs, so the price inputs have one root."""
    menus = pinned_bytes(base, spec["topology"])
    check_roster(plan, campaign_json(menus))
    costs = _campaign_costs(spec, base, plan)
    if MXL1_TOKEN in plan.get("must_understand", ()):
        units = dict(plan["units"])
        for name, menu in costs["per_unit"].items():
            planes = [row["mxl1"] for fmt, row in menu.items() if is_mxl1_format_name(fmt)]
            if planes:
                require(all(p == planes[0] for p in planes), f"{name}: MXL1 rungs have different source planes")
                units[name] = units[name] | dict(mxl1=planes[0])
        plan = plan | dict(units=units)
    refs = dict(topology=write(output, "topology.json", menus), sensitivity=[write(output, "sensitivity.json", codec.encoded(costs))])
    sparse = costs if isinstance(costs, SparseReleaseCosts) else None
    if sparse:
        refs["sparse_pool"] = dict(base=str(base.absolute()), sha256=codec.sha256(spec["b2_pool"]))
    forwarded = {k: spec[k] for k in _PRICING if k in spec}
    ref = assemble_pqx_prices(plan | refs | forwarded, output, output, gate_estimator=POOL_GATE_ESTIMATOR, sparse=sparse)
    return ref, read_pin(output, read_pin(output, ref)["schedule"])


def routed_menus(schedule, info, rungs):
    """``(experts, owners, menus, cells)``: the price cells of every routed expert at the tier rungs, for ``tier_table``."""
    escapes, menus, rung_of = schedule.get("row_collapse_escapes", {}), defaultdict(list), {_format(q, schedule): q for q in rungs}
    missing = schedule.get("not_encoded", {})
    for menu in schedule["blocks"]:
        members = list(menu[0]["assignment"])
        if members[0] in info.roles:
            owners = {info.roles[m][:2] for m in members}
            require(len(owners) == 1, "per-expert tiers need must_understand per_expert_mixed_k")
            menus[owners.pop()].append((members, menu))
    experts, cells = sorted(menus), []
    require(experts, "the PQX schedule has no routed expert")
    for i, expert in enumerate(experts):
        for members, menu in menus[expert]:
            roles = tuple(info.roles[m][2] for m in members)
            priced = [(rung_of.get(next(iter(o["assignment"].values()))), Fraction(o["loss"])) for o in menu]
            cells += [(i, roles, q, loss) for q, loss in priced if q is not None]
            cells += [(i, roles, q, None) for fmt, q in rung_of.items()
                      if any(fmt in escapes.get(m, ()) or fmt in missing.get(m, ()) for m in members)]
    owners = [pqx_owner_ranks(info.units[menus[e][0][0][0]], info.degree, e) or tuple(range(info.degree)) for e in experts]
    return experts, owners, menus, cells


def check_owner_slot_affine(owner, by_slot, degree):
    """Verify uniform affine ``(base_res, step_res)`` per slot across admitted rungs of one owner."""
    require(by_slot, f"owner {owner}: no admitted routed option")
    slots = sorted(by_slot)
    if len(slots) == 1:
        base_res, step_res = by_slot[slots[0]], (0,) * degree
    else:
        c0, c1 = slots[0], slots[1]
        res0, res1, dc = by_slot[c0], by_slot[c1], c1 - c0
        require(all((res1[r] - res0[r]) % dc == 0 for r in range(degree)), f"owner {owner}: routed resident bytes are not linear in tier slots")
        step_res = tuple((res1[r] - res0[r]) // dc for r in range(degree))
        base_res = tuple(res0[r] - c0 * step_res[r] for r in range(degree))
        for slot, res in by_slot.items():
            want = tuple(base_res[r] + slot * step_res[r] for r in range(degree))
            require(res == want, f"owner {owner}: routed resident bytes are non-affine at slot {slot}")
    require(all(step_res[r] >= 0 for r in range(degree))
            and all(base_res[r] == 0 and step_res[r] == 0 for r in range(degree) if r not in owner),
            f"owner {owner}: unexpected routed byte step {step_res} or base {base_res}")
    return base_res, step_res


def _owner_rung_bytes(owner, rows, experts, menus, rungs, costs, schedule, degree):
    """Each expert can have its own intercept. Only the slope has to be common."""
    slots = {_format(q, schedule): cost for q, cost in zip(rungs, costs)}
    lattice = MXL1_TOKEN in schedule.get("must_understand", ())
    first, step, uniform = [], None, {}
    for e in rows:
        options = [{slots[fmt]: o["resident_bytes"] for o in menu
                    if len(set(o["assignment"].values())) == 1 and (fmt := next(iter(o["assignment"].values()))) in slots}
                   for _, menu in menus[experts[e]]]
        by_slot = {s: tuple(map(sum, zip(*(part[s] for part in options)))) for s in set.intersection(*(set(m) for m in options))}
        require(by_slot, f"owner {owner}: no admitted routed option")
        if not lattice:
            for slot, res in by_slot.items():
                require(uniform.setdefault(slot, res) == res, f"owner {owner}: routed experts differ in resident bytes at slot {slot}")
            continue
        a = min(by_slot)
        first.append((a, by_slot[a]))
        for s, res in by_slot.items():
            if s == a:
                continue
            if step is None:
                step = tuple((x-y)//(s-a) for x, y in zip(res, by_slot[a]))
            if min(step) < 0 or any(x-y != (s-a)*d for x, y, d in zip(res, by_slot[a], step)):
                return None
    if not lattice:
        base, step = check_owner_slot_affine(owner, uniform, degree)
        return tuple(n * len(rows) for n in base), step
    step = step or (0,) * degree
    return tuple(sum(res[r] - s*step[r] for s, res in first) for r in range(degree)), step


def _solve_joint_subproblem(dense_blocks, routed_blocks, fixed_res, arm_caps, scope_digest, *, limits=None):
    """Solve exact minimum-loss joint dense+routed assignment under ``arm_caps`` via Rust ``solve_pact_v2``."""
    blocks = [[(tuple(sorted(o["assignment"].items())), Fraction(o["loss"]), o["resident_bytes"]) for o in menu]
              for menu in dense_blocks]
    blocks.extend([(((key, tag),), loss, res) for tag, loss, res in options] for key, options in routed_blocks)
    return solve_additive_blocks(blocks, fixed_res, arm_caps, scope_digest, solver=solve_pact_v2, limits=limits)


def solve_joint_from_curves(owner_list, curves, dense_blocks, fixed_res, arm_caps, scope_digest, dense_min, degree):
    """Exact joint dense+routed assignment ``(chosen_u_by_owner, dense_assignment)`` from per-owner Pareto curves.

    Shared between ``_plan_joint_arms`` and offline replay so TP1, symmetric-dense EP2, rank-partitioned PP2,
    and general multi-owner topologies all execute one exact production solver contract.
    """
    disjoint_owners = len({r for o in owner_list for r in o}) == sum(len(o) for o in owner_list)
    symmetric_dense = all(len(set(o["resident_bytes"])) == 1 for m in dense_blocks for o in m)
    single_rank_dense = all(sum(1 for r in range(degree) if any(o["resident_bytes"][r] > 0 for o in m)) <= 1 for m in dense_blocks)

    def _project_1d(blocks, r):
        return [[dict(assignment=o["assignment"], loss=o["loss"], resident_bytes=[o["resident_bytes"][r]]) for o in m] for m in blocks]

    if len(owner_list) == 1:
        o = owner_list[0]
        if symmetric_dense and all(len(set(res)) == 1 for _, _, res in curves[o]) and len(set(fixed_res)) == 1:
            cap1 = (min(arm_caps),)
            opts = [(str(u), loss_f, (res[0],)) for u, loss_f, res in curves[o]]
            sol = _solve_joint_subproblem(_project_1d(dense_blocks, 0), [("__routed__", opts)], (fixed_res[0],), cap1, scope_digest)
        else:
            opts = [(str(u), loss_f, res) for u, loss_f, res in curves[o]]
            sol = _solve_joint_subproblem(dense_blocks, [("__routed__", opts)], fixed_res, arm_caps, scope_digest)
        if sol is None:
            return None
        return {o: int(sol["__routed__"])}, {k: v for k, v in sol.items() if k != "__routed__"}

    if disjoint_owners and symmetric_dense:
        # Collapse symmetric-dense multi-owner (e.g. ep2) into an exact 1D problem over scalar dense byte breakpoints.
        rank_d_cap = min(arm_caps[r] - fixed_res[r] for r in range(degree))
        allow_by_owner = {
            o: [(u, loss_f, min(rank_d_cap, *(arm_caps[r] - fixed_res[r] - res[r] for r in o))) for u, loss_f, res in curves[o]]
            for o in owner_list
        }
        d_breaks = sorted({d for rows_o in allow_by_owner.values() for _, _, d in rows_o if d >= dense_min[0]})
        if not d_breaks:
            return None
        max_d = d_breaks[-1]
        seen_tags, combined = set(), []
        for d_cap in d_breaks:
            picks_o = []
            for o in owner_list:
                ok = [entry for entry in allow_by_owner[o] if entry[2] >= d_cap]
                if not ok:
                    picks_o = None
                    break
                picks_o.append(ok[-1])
            if picks_o is None:
                continue
            tag = ",".join(str(p[0]) for p in picks_o)
            if tag in seen_tags:
                continue
            seen_tags.add(tag)
            tightest_d = min(p[2] for p in picks_o)
            combined.append((tag, sum((p[1] for p in picks_o), Fraction(0)), (max_d - tightest_d,)))
        if not combined:
            return None
        sol = _solve_joint_subproblem(_project_1d(dense_blocks, 0), [("__routed__", combined)], (0,), (max_d,), scope_digest)
        if sol is None:
            return None
        return (
            {o: int(tok) for o, tok in zip(owner_list, sol["__routed__"].split(","), strict=True)},
            {k: v for k, v in sol.items() if k != "__routed__"},
        )

    if disjoint_owners and single_rank_dense and len(owner_list) == degree and all(len(o) == 1 for o in owner_list):
        # Rank-partitioned topology (e.g. pp2): solve each rank as an independent exact 1D problem.
        per_rank, dense_asgn = {}, {}
        for o in owner_list:
            r = o[0]
            blocks_r = [m for m in dense_blocks if any(opt["resident_bytes"][r] > 0 for opt in m)]
            opts = [(str(u), loss_f, (res[r],)) for u, loss_f, res in curves[o]]
            sol = _solve_joint_subproblem(_project_1d(blocks_r, r), [("__routed__", opts)], (fixed_res[r],), (arm_caps[r],), scope_digest)
            if sol is None:
                return None
            per_rank[o] = int(sol["__routed__"])
            for k, v in sol.items():
                if k != "__routed__":
                    dense_asgn[k] = v
        # Zero-byte dense blocks (if any) take their minimum-loss option.
        for m in dense_blocks:
            if not any(any(opt["resident_bytes"][r] > 0 for r in range(degree)) for opt in m):
                best_opt = min(m, key=lambda o: Fraction(o["loss"]))
                dense_asgn.update(best_opt["assignment"])
        return per_rank, dense_asgn

    routed_blocks = [(f"__routed_{i}__", [(str(u), loss_f, res) for u, loss_f, res in curves[o]]) for i, o in enumerate(owner_list)]
    sol = _solve_joint_subproblem(dense_blocks, routed_blocks, fixed_res, arm_caps, scope_digest)
    if sol is None:
        return None
    routed_keys = {f"__routed_{i}__" for i in range(len(owner_list))}
    return (
        {o: int(sol[f"__routed_{i}__"]) for i, o in enumerate(owner_list)},
        {k: v for k, v in sol.items() if k not in routed_keys},
    )


def _variable_arms(joint_specs, schedule, info, experts, menus, rungs, tables, dense, low, high, certificates):
    from .pact_v2_binder import solve_pqx_schedule
    from .pqx_routed_curve import RoutedCurve

    formats = {_format(q, schedule): q for q in rungs}
    owner = tuple(range(info.degree))
    # TP1 and TP2 place every expert on every rank. Each active plan of a layer has the same map charge on each rank.
    fees = {(layer, codec): entries["table", 0, moe_plan_table(codec, layer)][1][0]
            for layer, entries in tables.items() for codec in ("URTQ1", "MXL1")}
    require(all(len(menus[e]) == 1 and all(len(set(o["assignment"].values())) == 1 for o in menus[e][0][1])
                for e in experts), "MXL1 requires one common rung per expert")
    curve, results = None, {}
    for name, caps in joint_specs:
        # Small instances retain the full discrete optimum, including non-hull choices.
        if len(experts) <= 32:
            result = solve_pqx_schedule(schedule, WorkloadCaps(None, tuple(caps), None, None))
            if result.complete and result.status == "complete":
                point, = result.points
                chosen = dict(point.assignment)
                results[name] = tuple(formats[chosen[menus[e][0][0][0]]] for e in experts)
                continue
            require(result.complete and result.status == "infeasible", f"{name}: incomplete MXL1 allocation")
        if curve is None:
            curve = RoutedCurve(experts, menus, formats, fees)
        budget = [caps[r] - info.fixed_resident[r] for r in owner]
        options = curve.window(budget, low, high)
        solved = options and solve_joint_from_curves([owner], {owner: options}, dense, info.fixed_resident,
                                                     caps, info.scope_digest, low, info.degree)
        if solved:
            results[name], certificates[name] = curve.pack(solved[0][owner], budget, dense, solved[1])
        else:
            # The pinned solve still has to prove or refuse this concrete assignment.
            results[name] = tuple(curve.paths[0][1])
    return results


def _plan_joint_arms(joint_specs, schedule, info, experts, owners, menus, losses, available, config, *, certificates=None):
    """Joint dense and routed allocations, sharing the routed curves across caps."""
    require(not _mixed_native_layers(info.menus, info.roles), "joint PACT requires pure-trellis routed MoE layers")
    rungs, degree = config.tier_rungs, info.degree
    _, costs = _tier_slots(rungs)
    routed_units = {m for menu in menus.values() for members, _ in menu for m in members}
    dense_blocks = [menu for menu in schedule["blocks"] if routed_units.isdisjoint(menu[0]["assignment"])]
    dense_min = [sum(min(o["resident_bytes"][r] for o in m) for m in dense_blocks) for r in range(degree)]
    dense_max = [sum(max(o["resident_bytes"][r] for o in m) for m in dense_blocks) for r in range(degree)]
    tables = urtq1_moe_plan_tables(info.units, info.roles, info.gated, degree, info.runtime, must_understand=info.must_understand)
    lattice = MXL1_TOKEN in info.must_understand
    mixed = lattice and "URTQ1" in schedule["codec_family"].values()
    # With one routed codec every layer keeps the tables of its plan. _variable_arms prices the maps of a mixed menu.
    codec = "MXL1" if lattice else "URTQ1"
    table_res = [sum(v[1][r] for layer, t in tables.items() for k, v in t.items() if k[2] == moe_plan_table(codec, layer)) for r in range(degree)]
    fixed_res = tuple(info.fixed_resident[r] + table_res[r] for r in range(degree))

    owner_list = sorted(set(owners))
    owner_meta = {}
    for owner in owner_list:
        rows = [e for e, o in enumerate(owners) if o == owner]
        affine = None if mixed else _owner_rung_bytes(owner, rows, experts, menus, rungs, costs, schedule, degree)
        if affine is None:
            require(owner_list == [tuple(range(degree))], "MXL1 needs TP1 or TP2")
            return _variable_arms(joint_specs, schedule, info, experts, menus, rungs, tables, dense_blocks, dense_min, dense_max,
                                  certificates if certificates is not None else {})
        base_total, step_res = affine
        min_u = sum(min(costs[k] for k in range(len(costs)) if available[e, k]) for e in rows)
        max_u = sum(max(costs[k] for k in range(len(costs)) if available[e, k]) for e in rows)
        owner_meta[owner] = dict(rows=rows, base_total=base_total, step_res=step_res, min_u=min_u, max_u=max_u)

    min_picks = tuple(rungs[next(k for k in range(len(rungs)) if available[e, k])] for e in range(len(experts)))
    per_arm_bounds, max_dp_slots = {}, {o: owner_meta[o]["min_u"] for o in owner_list}
    for name, arm_caps in joint_specs:
        min_needed = [fixed_res[r] + dense_min[r] + sum(owner_meta[o]["base_total"][r] + owner_meta[o]["min_u"] * owner_meta[o]["step_res"][r]
                                                        for o in owner_list) for r in range(degree)]
        if any(min_needed[r] > arm_caps[r] for r in range(degree)):
            per_arm_bounds[name] = None
            continue
        bounds = {}
        feasible = True
        for o in owner_list:
            meta = owner_meta[o]
            other_min = [fixed_res[r] + dense_min[r] + sum(owner_meta[o2]["base_total"][r] + owner_meta[o2]["min_u"] * owner_meta[o2]["step_res"][r]
                                                           for o2 in owner_list if o2 != o) for r in range(degree)]
            other_max = [fixed_res[r] + dense_max[r] + sum(owner_meta[o2]["base_total"][r] + owner_meta[o2]["max_u"] * owner_meta[o2]["step_res"][r]
                                                           for o2 in owner_list if o2 != o) for r in range(degree)]
            pos_ranks = [r for r in range(degree) if meta["step_res"][r] > 0]
            if not pos_ranks:
                u_hi = u_floor = meta["max_u"]
            else:
                u_hi = min([meta["max_u"], *((arm_caps[r] - other_min[r] - meta["base_total"][r]) // meta["step_res"][r] for r in pos_ranks)])
                u_floor = min([meta["max_u"], *((arm_caps[r] - other_max[r] - meta["base_total"][r]) // meta["step_res"][r] for r in pos_ranks)])
            if u_hi < meta["min_u"]:
                feasible = False
                break
            bounds[o] = (u_hi, u_floor)
            max_dp_slots[o] = max(max_dp_slots[o], u_hi)
        per_arm_bounds[name] = bounds if feasible else None

    if not any(v is not None for v in per_arm_bounds.values()):
        return {name: min_picks for name, _ in joint_specs}

    dp_tables = build_owner_tier_tables(losses, available, owners, max_dp_slots, config)
    results = {}
    for name, arm_caps in joint_specs:
        bounds = per_arm_bounds[name]
        if bounds is None:
            results[name] = min_picks
            continue
        curves = {}
        for o in owner_list:
            meta = owner_meta[o]
            u_hi, u_floor = bounds[o]
            raw = dp_tables.curve(o, u_hi, u_floor)
            curves[o] = [(u, loss_f, tuple(meta["base_total"][r] + u * meta["step_res"][r] for r in range(degree))) for u, loss_f in raw]
        require(all(curves.values()), f"arm {name}: empty routed Pareto curve within feasible slot bounds")
        solved = solve_joint_from_curves(owner_list, curves, dense_blocks, fixed_res, arm_caps, info.scope_digest, dense_min, degree)
        results[name] = min_picks if solved is None else dp_tables.backtrack(solved[0])[0]
    return results


def pin_routed_rungs(schedule, experts, menus, rungs):
    """The schedule with one option for each expert stack: every expert at its rung. Dense menus stay."""
    stacks, names = {}, {q: _format(q, schedule) for q in set(rungs)}
    for expert, rung in zip(experts, rungs, strict=True):
        for _, menu in menus[expert]:
            option, = (o for o in menu if set(o["assignment"].values()) == {names[rung]})
            stacks.setdefault(expert[0], []).append(option)
    routed = {m for menu in menus.values() for members, _ in menu for m in members}
    blocks = [menu for menu in schedule["blocks"] if routed.isdisjoint(menu[0]["assignment"])]
    for parts in stacks.values():
        blocks.append([parts[0] | dict(
            assignment={u: f for o in parts for u, f in o["assignment"].items()}, loss=str(sum(Fraction(o["loss"]) for o in parts)),
            wire_bytes=sum(o["wire_bytes"] for o in parts), resident_bytes=[sum(col) for col in zip(*(o["resident_bytes"] for o in parts))])])
    return schedule | dict(blocks=blocks)


def repair_uniform(available, column, rungs):
    """``(rung of each expert, experts without a rung)`` of the repaired control: an expert whose cell escapes at the uniform rung takes its lowest
    admitted rung above it. Every other expert keeps the uniform rung."""
    picks = [next((q for q, ok in zip(rungs[column:], row[column:]) if ok), None) for row in available]
    return picks, [e for e, q in enumerate(picks) if q is None]


def check_inputs(spec, plan, memory):
    """``(DP config, budget of each rank)`` of a solve spec, before anything is priced."""
    require(spec.keys() <= _FIELDS, f"unsupported PQX solve fields {sorted(spec.keys() - _FIELDS)}")
    pooled_objective(spec)
    require(type(spec.get("uniform_repair_next_rung", False)) is bool, "uniform_repair_next_rung is true or false")
    require(spec.get("runtime") in (None, PQX_RUNTIME), f"unknown PQX runtime {spec.get('runtime')!r}")
    if "routing_prior_beta" in spec:
        beta = spec["routing_prior_beta"]
        require(type(beta) in (int, float) and math.isfinite(beta) and 0.0 < beta < 1.0,
                "routing_prior_beta must lie in (0, 1)")
    config = TieredDPConfig(tuple(spec["tier_rungs"]), min_rung_q256=spec["min_rung_q256"])
    for rung in config.tier_rungs:
        _format(rung, plan)
    targets = spec.get("target_rungs", [])
    uniform = spec.get("uniform_rungs", [])
    joint = spec.get("target_resident_bytes", [])
    require(isinstance(targets, list) and isinstance(uniform, list) and isinstance(joint, list),
            "target_rungs, uniform_rungs and target_resident_bytes must be lists")
    require(bool(targets or uniform or joint), "PQX solve needs at least one target_rungs, target_resident_bytes or uniform_rungs arm")
    require(len(set(targets)) == len(targets) and len(set(uniform)) == len(uniform) and set(uniform) <= set(config.tier_rungs),
            "duplicate targets, or a uniform rung outside tier_rungs")
    budget = rank_budget(spec, plan, memory)
    min_cap = min(budget[0])
    for entry in joint:
        require(entry == "cap" or (type(entry) is int and 0 < entry <= min_cap),
                f"target_resident_bytes entry {entry!r} must be 'cap' or a positive integer <= {min_cap}")
    require(len(set(joint)) == len(joint), "duplicate target_resident_bytes")
    if targets or uniform:
        check_rungs({*targets, *uniform}, budget[2], plan["release_topology"])
    return config, budget


def check_request(spec, base):
    """Refuse a solve whose budget, arms or reader are invalid. It needs no pool, so a campaign checks each request before its first GPU job."""
    plan = read_pin(base, spec["plan_inputs"])
    check_inputs(spec, plan, release_memory(plan))
    if spec.get("runtime"):
        schedule_identity(plan)


def planned_arms(spec, plan, memory, schedule):
    """``(summary, rows, schedule of an arm by name)`` from the pinned inputs alone: the summary with the refused arms, and what each arm to solve is."""
    config, (caps, outside, row) = check_inputs(spec, plan, memory)
    targets, uniform, joint = spec.get("target_rungs", []), spec.get("uniform_rungs", []), spec.get("target_resident_bytes", [])
    topology = plan["release_topology"]
    info, envelope = pqx_schedule_info(schedule, verify_options=True), memory["envelopes"].get(topology)
    require(allows_v11(plan) == allows_v11(schedule), "quarter-rate capability differs from the plan")
    require(info.runtime == spec.get("runtime"), "schedule runtime differs from solve inputs")
    if MXL1_TOKEN in info.must_understand or "codec_family" in plan:
        require(plan.get("codec_family") == schedule.get("codec_family") and MXL1_TOKEN in plan["must_understand"]
                and MXL1_TOKEN in info.must_understand and set(plan["codec_family"]) == set(map(str, config.tier_rungs)),
                "MXL1 rungs differ from the plan")
        require(all(plan["units"][n].get("mxl1") == u.get("mxl1") for n, u in info.units.items()
                    if "mxl1" in plan["units"][n]), "MXL1 schedule plane differs from price inputs")
    expected_beta = float(spec.get("routing_prior_beta", DEFAULT_ROUTING_PRIOR_BETA))
    prior = schedule.get("routing_prior")
    objective = pooled_objective(spec, sparse="not_encoded" in schedule)
    routed_stacks = {stack for stack, _, _ in info.roles.values()}
    require(isinstance(prior, dict)
            and prior.keys() == {"schema", "source", "evidence_kind", "beta", "stacks"} | ({"objective"} if objective else set())
            and prior.get("objective") == objective
            and prior["schema"] == ROUTING_PRIOR_SCHEMA
            and prior["source"] == ROUTING_PRIOR_SOURCE
            and prior["evidence_kind"] == ROUTING_EVIDENCE_KIND
            and type(prior["beta"]) in (int, float) and math.isfinite(prior["beta"])
            and math.isclose(float(prior["beta"]), expected_beta, rel_tol=0.0, abs_tol=1e-12)
            and isinstance(prior["stacks"], dict)
            and prior["stacks"].keys() == routed_stacks,
            "schedule routing_prior is missing, incomplete, or disagrees with solve inputs")
    stack_keys = {
        "cells", "experts", "active_experts", "zero_exposure_experts", "spans", "df_w",
        "total_exposure", "mode", "k", "w", "t", "monotonicity_inversions",
    }
    for stack, srec in prior["stacks"].items():
        require(isinstance(srec, dict) and srec.keys() == stack_keys
                and isinstance(srec["cells"], list) and bool(srec["cells"])
                and all(isinstance(c, list) and len(c) == 2 and all(isinstance(x, str) and bool(x) for x in c) for c in srec["cells"])
                and all(type(srec[f]) is int for f in ("experts", "active_experts", "zero_exposure_experts", "spans", "df_w", "monotonicity_inversions"))
                and srec["experts"] >= 2 and srec["active_experts"] >= 2 and srec["spans"] >= 2 and srec["df_w"] > 0
                and srec["monotonicity_inversions"] >= 0
                and srec["active_experts"] + srec["zero_exposure_experts"] == srec["experts"]
                and type(srec["total_exposure"]) in (int, float) and math.isfinite(srec["total_exposure"]) and srec["total_exposure"] > 0
                and srec["mode"] in ("eb", "full_pool")
                and ((srec["mode"] == "full_pool" and srec["k"] is None)
                     or (srec["mode"] == "eb" and type(srec["k"]) in (int, float) and math.isfinite(srec["k"]) and srec["k"] >= 0))
                and type(srec["w"]) in (int, float) and math.isfinite(srec["w"]) and srec["w"] >= 0
                and type(srec["t"]) in (int, float) and math.isfinite(srec["t"]),
                f"{stack}: invalid schedule routing_prior stack summary")
    runtime = schedule_identity(plan) if spec.get("runtime") else None
    if row is None:
        if topology == "tp2":
            floor, basis = memory["tp2_projection"]["reserve_floor_bytes"], "tp2_projected_non_kv"
        else:
            tp1 = memory["envelopes"]["tp1"]
            reference = next((r for r in tp1["contexts"] if r["tokens"] >= spec.get("max_model_len", spec["context_tokens"])), None)
            require(reference is not None, f"{topology}: no reserve floor for this context")
            floor, basis = reference["reserve_bytes"] + tp1["runtime_buffer_bytes"], "tp1_reserve_plus_runtime_buffers"
            require(not runtime or spec["reserve_bytes"] >= floor, f"{topology}: reserve_bytes must be at least {floor} per rank")
    experts, owners, menus, cells = routed_menus(schedule, info, config.tier_rungs)
    has_lookups = any(u["structure"] in LOOKUP_STRUCTURES for u in info.units.values())
    losses, available = tier_table(cells, len(experts), config.tier_rungs, ("gate", "up", "down") if info.gated else ("up", "down"))
    arms = {f"tier-{t}": picks for t, (picks, _) in zip(targets, solve_owner_tiers(losses, available, owners, targets, config))} if targets else {}
    certificates = {}
    if joint:
        joint_specs = [(_joint_arm_name(entry), _arm_caps(_joint_arm_name(entry), caps)) for entry in joint]
        arms |= _plan_joint_arms(joint_specs, schedule, info, experts, owners, menus, losses, available, config, certificates=certificates)
    free = free_floor(spec, topology, memory)
    summary = dict(schema=SUMMARY_SCHEMA, inputs={k: v for k, v in spec.items() if k != "workers"}, runtime=runtime, resident_caps=list(caps), experts=len(experts),
                   common_rung="gate, up and down of an expert", bytes_outside_weights=[n + free for n in outside],
                   free_floor_bytes=free, envelope=row and envelope | dict(contexts=[row]), deployment=deployment(spec, topology, memory),
                   escaped_expert_rungs={str(q): int(n) for q, n in zip(config.tier_rungs, (~available).sum(0))}, arms={})
    facts = {name: dict(routed_search=cert) for name, cert in certificates.items()}
    refused, escapes = summary["arms"], schedule.get("row_collapse_escapes", {})
    for q in uniform:
        column, name = config.tier_rungs.index(q), f"uniform-{q}"
        escaped = (~available[:, column]).nonzero()[0].tolist()
        if escaped:
            refused[name] = dict(status="refused_escaped_cells", experts=[list(experts[e]) for e in escaped])
        else:
            arms[name] = (q,) * len(experts)
        if spec.get("uniform_repair_next_rung"):
            picks, stuck = repair_uniform(available, column, config.tier_rungs)
            if stuck:
                refused[f"{name}-repaired"] = dict(status="refused_no_higher_rung", experts=[list(experts[e]) for e in stuck])
                continue
            arms[f"{name}-repaired"] = picks
            facts[f"{name}-repaired"] = dict(repaired_expert_count=len(escaped), repaired_experts=[dict(expert=list(experts[e]), rung=picks[e]) for e in escaped],
                                             repaired_cells=[[m, _format(q, schedule)] for e in escaped for members, _ in menus[experts[e]] for m in members if _format(q, schedule) in escapes.get(m, ())])
    rows, limit = {}, row and row.get("control_q256", row["max_routed_q256"])
    experimental = has_lookups or MXL1_TOKEN in info.must_understand or free != memory["free_floor_bytes"] or "flip_mu" in spec
    for name, picks in arms.items():
        mean = Fraction(sum(picks), len(picks))
        rows[name] = dict(use=arm_use(name, mean, row, experimental=experimental, runtime=runtime), routed_mean_bpw=str(mean / 256),
                          tier_counts={str(q): n for q, n in sorted(Counter(picks).items())}, **facts.get(name, {}))
        if row is None:
            rows[name].update(memory_basis="UNMEASURED", reserve_bytes=spec["reserve_bytes"], reserve_floor_bytes=floor,
                              reserve_basis=basis, mem_available_basis="minimum_across_hosts")
        else:
            rows[name]["memory_basis"] = "MEASURED" if free == memory["free_floor_bytes"] and row["basis"] == "MEASURED" and mean <= max(row["measured_q256"]) else "PROJECTED"
            if not name.startswith("pact-") and mean > limit:  # A repair lifts the mean above the uniform rate that ``check_rungs`` admitted.
                refused[name] = rows.pop(name) | dict(status="refused_control_rate", highest_control_bpw=str(Fraction(limit, 256)))
    return summary, rows, lambda name: pin_routed_rungs(schedule, experts, menus, arms[name])


def release_memory(plan):
    return detect_profile(plan["model"], config={k: plan[k] for k in ("model_type", "architectures")}).release().memory


def _case(root, ref, summary, arm_caps=None):
    """The inputs of the exact solver for one arm."""
    return dict(receipt=None, expected_scope=None, lane="pqx", schedule=pin(root, ref), workload=decode_workload(),
                caps=WorkloadCaps(None, tuple(summary["resident_caps"]) if arm_caps is None else tuple(arm_caps), None, None),
                objective="workload_ms", goal="optimum")


def solve_tiers(spec, base, output, publish):
    """Price the campaign, solve each arm and write ``tiered_frontier.json``. ``publish(name, document, root=, inputs=)`` writes the files of a
    solved arm. Pool units and arms run on ``workers`` processes, by default one for each CPU. No output byte depends on their number."""
    plan, workers = read_pin(base, spec["plan_inputs"]), spec.get("workers")
    require(workers is None or type(workers) is int and workers > 0, "PQX solve workers")
    memory = release_memory(plan)
    check_inputs(spec, plan, memory)
    prices, schedule = price_campaign(spec, base, output, plan)
    summary, rows, arm_schedule = planned_arms(spec, plan, memory, schedule)
    summary |= dict(prices=prices, decision=write(output, "decision.json", pinned_bytes(base, spec["b2_pool"]["decision"])))

    def case(name):
        ref = write(output, f"{name}/schedule.json", codec.encoded(arm_schedule(name)))
        summary["arms"][name] = rows[name] | dict(schedule=ref)
        return name, _case(output, ref, summary, _arm_caps(name, summary["resident_caps"]))

    for name, document, files in ordered_process_map(partial(_solve_arm, output, publish), map(case, rows), max_workers=workers):
        summary["arms"][name] |= arm_result(document, plan, summary) | files
    write(output, "tiered_frontier.json", codec.encoded(summary))


def _solve_arm(output, publish, case):
    """``(name, frontier document, pins of the files)`` of one arm, in a worker process."""
    name, inputs = case
    document = solve_and_publish_v2(**inputs)
    return name, document, publish(name, document, root=output, inputs=inputs)[1] if document["points"] else {}


def extract_component_choices(assignment, units) -> dict[str, dict[str, str]]:
    """Group only the scheduled lookup tables by structure."""
    choices = {}
    for name, unit in units.items():
        kind = unit["structure"]
        if kind in LOOKUP_STRUCTURES:
            choices.setdefault(kind, {})[name] = assignment[name]
    return choices


def compile_allocation_for_components(assignment, units, *, seed=0) -> dict[str, dict]:
    """Return checkpoint compile entries for resident embeddings; fail closed on PLE sidecars, BF16_HOST or unseeded rings."""
    require(type(seed) is int, "invalid embedding seed")
    components = extract_component_choices(assignment, units)
    require(not components.get("ple"),
            f"PLE sidecar choices cannot be compiled into model.safetensors: {sorted(components.get('ple', ()))}")
    allocation = {}
    for name, fmt in components.get("embed_tokens", {}).items():
        require(fmt != HOST_BF16_FORMAT, f"{name}: BF16_HOST requires separate host placement, not checkpoint compile")
        unit = units[name]
        pqx_lookup_bytes(name, unit, fmt, None)
        if fmt != "BF16":
            require("seed" in unit and type(unit["seed"]) is int and unit["seed"] == seed,
                    f"{name}: compiler seed {seed} differs from or lacks priced embedding seed {unit.get('seed')!r}")
        allocation[name] = dict(format=fmt) if fmt == "BF16" else dict(format=fmt, seed=seed)
    return allocation


def arm_result(document, plan, summary):
    """The summary row of one solved arm. ``bpp`` counts the stored planes and scales of the quantizable parameters, and is exact. The arm fits a
    host with ``required_mem_available_bytes``. Dense rates are always controlled by PACT (``dense_mix == "pact"``)."""
    if not document["points"]:
        return dict(status=document["status"], refusal=document["first_refusal"])
    point, = document["points"]
    components = extract_component_choices(point["assignment"], plan["units"])
    tied_wire = sum(pqx_lookup_bytes(n, plan["units"][n], fmt, plan.get("unified_memory")).disk_bytes
                    for n, fmt in components.get("embed_tokens", {}).items() if plan["units"][n].get("tied"))
    bpp = Fraction(8 * (point["wire_bytes"] - point["breakdown"]["fixed_wire"] - tied_wire), plan["quantizable_params"])
    return dict(status=document["status"], loss=point["loss"], loss_scale=document["loss_scale"], wire_bytes=point["wire_bytes"],
                resident_by_rank=point["resident_by_rank"], bpp=str(bpp), payload_bpp=float(bpp), dense_mix="pact",
                required_mem_available_bytes=[a + b for a, b in zip(point["resident_by_rank"], summary["bytes_outside_weights"], strict=True)],
                **components)


def verify_arm(summary, root, plan, name):
    """``(summary row, assignment)`` of a solved arm, after everything that the summary says about it is derived again from the pinned prices.

    The arms are planned again, the schedule of the arm must be the planned one, a fresh solve must give the frontier document, and the assignment and the replay
    proposal must be those of its one point. So a summary, an assignment or a use that differs from the solve is refused, also under a new pin."""
    prices = read_pin(root, summary["prices"])
    prices_inputs, schedule = prices["inputs"], read_pin(root, prices["schedule"])
    spec_inputs = summary["inputs"]
    for key in _PRICING:
        require((key in prices_inputs) == (key in spec_inputs) and prices_inputs.get(key) == spec_inputs.get(key),
                f"summary inputs[{key!r}] differs from priced inputs")
    require(isinstance(spec_inputs.get("topology"), dict) and isinstance(prices_inputs.get("topology"), dict)
            and isinstance(spec_inputs["topology"].get("sha256"), str)
            and prices_inputs["topology"].get("sha256") == spec_inputs["topology"]["sha256"],
            "summary topology differs from priced topology")
    # Stage 0 publishes canonical JSON. Reverse only the additions made in price_campaign.
    approved = {k: v for k, v in prices_inputs.items() if k not in ("sensitivity", "topology", "sparse_pool", *_PRICING)}
    if MXL1_TOKEN in approved.get("must_understand", ()):
        approved["units"] = {n: {k: v for k, v in unit.items() if k != "mxl1"} if unit["structure"] == "routed_moe" else unit
                             for n, unit in approved["units"].items()}
    require(codec.sha256(approved) == spec_inputs["plan_inputs"]["sha256"] and (plan == prices_inputs or plan == approved),
            "priced inputs differ from the decision-approved plan")
    sparse = None
    if "sparse_pool" in prices_inputs:
        pool = prices_inputs["sparse_pool"]
        require(pool["sha256"] == codec.sha256(spec_inputs["b2_pool"])
                and summary["decision"]["sha256"] == spec_inputs["b2_pool"]["decision"]["sha256"], "sparse pool pin changed")
        pinned_bytes(root, summary["decision"])
        sparse = _campaign_costs(spec_inputs, Path(pool["base"]), approved)
        require(isinstance(sparse, SparseReleaseCosts), "expected a verified sparse pool")
    plan = prices_inputs
    verify_pqx_routing_prior(schedule, prices_inputs, root, sparse=sparse)
    want, rows, arm_schedule = planned_arms(spec_inputs, plan, release_memory(plan), schedule)
    plain = lambda doc: campaign_json(codec.encoded(doc))
    require(all(summary.get(k) == v for k, v in plain(want).items() if k != "arms"), "the summary differs from the arms that its inputs plan")
    arm = summary["arms"][name]
    require(name in rows and codec.sha256(arm_schedule(name)) == arm["schedule"]["sha256"], f"arm {name}: another schedule than the planned one")
    raw, digest = pinned_bytes(root, arm["frontier"]), arm["frontier"]["sha256"]
    document = campaign_json(raw)
    replay_pareto_v2(document, raw, digest, point_id=None, **_case(root, arm["schedule"], want, _arm_caps(name, want["resident_caps"])))
    point, = document["points"]
    require(arm["points"].keys() == {point["point_id"]}, f"arm {name}: another point than that of its frontier")
    files = arm["points"][point["point_id"]]
    require(read_pin(root, files["assignment"]) == point["assignment"], f"arm {name}: the assignment is not that of the solved point")
    require(pinned_bytes(root, files["proposal"]) == replay_proposal_bytes(document, point, digest), f"arm {name}: the replay proposal is not that of the solved point")
    require(arm == plain(rows[name] | {k: arm[k] for k in ("schedule", "frontier", "points")} | arm_result(document, plan, want)), f"arm {name}: the summary row differs from its solve")
    return arm, point["assignment"]
