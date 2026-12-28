"""PACT over a PQX campaign: exact tiers for the routed experts, then the exact solver for everything else.

Each arm fixes one rung for every routed expert. A tier arm takes the rungs from the DP of ``pact_routed_tiered_dp``: its mean rate is the
target on each rank. A uniform arm is a control, and a repaired one is a separate arm that the spec asks for. The arm keeps the full menus of the dense units, so ``solve_pact_v2`` spends the rest of
the rank caps on them and reconciles every byte. An arm that selects an escaped cell, or that does not fit, is recorded and has no result.
Prices come only from a pool that a pinned decision record approves (``pqx_b2_pool``). A topology with a measured memory envelope in the model
profile takes its reserve, its routed rates and its dense rates from there. ``planned_arms`` derives all of this from the pinned inputs, so the exporter can derive it again
and trust no claim of the summary."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import partial

from . import pqx_runtime
from .digests import DIRECT_ASCII_STRICT as codec
from .io_engine import ordered_process_map
from .model_profiles import detect_profile
from .pact_campaign_io import campaign_json, pin, pinned_bytes, read_pin, require, write
from .pact_campaign_prices import assemble_pqx_prices
from .pact_routed_tiered_dp import TieredDPConfig, solve_owner_tiers, tier_table
from .pact_v2_binder import WorkloadCaps, decode_workload, replay_pareto_v2, solve_and_publish_v2
from .pact_v2_cli import replay_proposal_bytes
from .pqx_b2_pool import POOL_GATE_ESTIMATOR, pool_prices
from .pqx_schedule import PQX_RUNTIME, pqx_schedule_info
from .pqx_spec import EMBEDDING_LOOKUP_OWNERS, HOST_BF16_FORMAT, LOOKUP_STRUCTURES, pqx_lookup_bytes, pqx_owner_ranks
from .pqx_topology import TOPOLOGIES, check_roster
from .urtq_names import allows_v11, format_urtq_name, parse_urtq_format_name

SUMMARY_SCHEMA = "prismaquant.pqx_tiered_frontier.v2"
_MEMORY = {"mem_available_bytes", "context_tokens", "sequences", "kv_cache_bytes"}
_FIELDS = {"lane", "plan_inputs", "topology", "b2_pool", "tier_rungs", "min_rung_q256", "target_rungs", "uniform_rungs", "uniform_repair_next_rung", "experimental_dense_mix",
           "admission_limit_bytes", "reserve_bytes", "runtime", "workers", *_MEMORY}


def _format(rung, schedule):
    return format_urtq_name(rung // 256 if rung % 256 == 0 else rung / 256, allow_v11=allows_v11(schedule))


def rank_budget(spec, plan, memory):
    """``(weight cap of each rank, bytes outside the weights of each rank, envelope row)``.

    A host gives the memory that it has available before the start, less the free floor and within a tighter admission limit. The KV cache and the reserve
    come off once. ``kv_cache_bytes`` is the cache that the engine is told to allocate on each rank, and holds at least the requests of the spec. A topology with a measured
    envelope takes the reserve from its row, the first one that holds the context: it is the measured one, which leaves the KV cache out and includes the
    MoE workspace, and the runtime buffers of vLLM are weights that no plan holds. Any other topology states its reserve."""
    topology, given = plan["release_topology"], {k: spec[k] for k in (*_MEMORY, "admission_limit_bytes", "reserve_bytes") if k in spec}
    require(_MEMORY <= given.keys() and all(type(n) is int and n > 0 for n in given.values()),
            f"a PQX budget needs positive integers for the available memory, the context, the sequences and the KV cache: {given}")
    limit, envelope = min(given["mem_available_bytes"] - memory["free_floor_bytes"], given.get("admission_limit_bytes", given["mem_available_bytes"])), memory["envelopes"].get(topology)
    context, sequences, kv, row = given["context_tokens"], given["sequences"], given["kv_cache_bytes"], None
    require(("reserve_bytes" in given) != bool(envelope), f"{topology}: a measured envelope sets the reserve, and any other topology must state it")
    if envelope:
        row = next((r for r in envelope["contexts"] if r["tokens"] >= context), None)
        require(row is not None and sequences == envelope["sequences"], f"{topology}: {sequences} sequences of {context} tokens are outside the measured envelope")
        need, reserve = row["kv_bytes"], row["reserve_bytes"] + envelope["runtime_buffer_bytes"]
    else:
        need, reserve = max(context * token + sequences * window for token, window in zip(plan["kv"]["bytes_per_context_token"], plan["kv"]["window_bytes_per_sequence"], strict=True)), given["reserve_bytes"]
    require(kv >= need, f"{topology}: a KV cache of {kv} B does not hold {sequences} sequences of {context} tokens, which need {need} B")
    outside = [kv + reserve] * TOPOLOGIES[topology][0]
    caps = tuple(limit - n for n in outside)
    require(min(caps) > 0, f"no weight bytes remain on a rank: {caps}")
    return caps, outside, row


def deployment(spec, topology, memory):
    """``{env, args}`` of ``vllm serve`` for the memory settings that the budget charges, and for the ranks of the topology."""
    (ranks, degree), engine = TOPOLOGIES[topology], memory["engine"]
    args = {"--max-model-len": spec["context_tokens"], "--max-num-seqs": spec["sequences"], "--max-num-batched-tokens": engine["max_num_batched_tokens"],
            "--kv-cache-memory-bytes": spec["kv_cache_bytes"], "--gpu-memory-utilization": engine["gpu_memory_utilization"]}
    args |= ({"--tensor-parallel-size": degree} if degree > 1 else {}) | ({"--pipeline-parallel-size": ranks // degree} if ranks > degree else {})
    return dict(env=dict(PYTORCH_CUDA_ALLOC_CONF=engine["allocator"]),
                args=["--enforce-eager", *(str(x) for pair in args.items() for x in pair), *(["--enable-expert-parallel"] if topology == "ep2" else [])])


def check_rungs(rungs, row, topology):
    """An envelope row has the highest routed mean of a release, and at most one mean above it, for a control only."""
    if row is not None:
        bad = sorted(q for q in rungs if q > row["max_routed_q256"] and q != row.get("control_q256"))
        require(not bad, f"{topology}: routed means {bad} are outside the envelope at {row['tokens']} tokens")


def arm_use(name, mean_q256, row, *, experimental, runtime):
    """What an arm is for, from its kind and the policy alone. Only a ``release`` exports without a word. Without the bytes of the pinned runtime an arm is an
    ``estimate``, which never exports, and with dense rates outside a measured envelope it is an ``experiment``."""
    if not runtime:
        return "estimate"
    if experimental:
        return "experiment"
    return "release" if name.startswith("tier-") and (row is None or mean_q256 <= row["max_routed_q256"]) else "control"


def price_campaign(spec, base, output, plan):
    """``(pin of prices.json, schedule)``. The output gets the topology and the costs, so the price inputs have one root."""
    menus = pinned_bytes(base, spec["topology"])
    check_roster(plan, campaign_json(menus))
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
    if lookups or "lookup_prices" in plan:
        lookup = plan.get("lookup_prices", {})
        require(lookups and lookup.get("per_unit", {}).keys() == lookups
                and lookup.get("fit_ids_sha256") == costs["fit_ids_sha256"]
                and lookup.get("completion_mask_sha256") == costs["completion_mask_sha256"],
                "lookup prices differ from the planned units, draw or completion mask")
        costs["per_unit"].update(lookup["per_unit"])
    refs = dict(topology=write(output, "topology.json", menus), sensitivity=[write(output, "sensitivity.json", codec.encoded(costs))])
    ref = assemble_pqx_prices(plan | refs | {k: spec[k] for k in ("runtime",) if k in spec}, output, output,
                              gate_estimator=POOL_GATE_ESTIMATOR)
    return ref, read_pin(output, read_pin(output, ref)["schedule"])


def routed_menus(schedule, info, rungs):
    """``(experts, owners, menus, cells)``: the price cells of every routed expert at the tier rungs, for ``tier_table``."""
    escapes, menus, rung_of = schedule.get("row_collapse_escapes", {}), defaultdict(list), {_format(q, schedule): q for q in rungs}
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
            cells += [(i, roles, q, None) for fmt, q in rung_of.items() if any(fmt in escapes.get(m, ()) for m in members)]
    owners = [pqx_owner_ranks(info.units[menus[e][0][0][0]], info.degree, e) or tuple(range(info.degree)) for e in experts]
    return experts, owners, menus, cells


def _has_rates(assignment, bits, plan):
    """Each unit has the rate of the first entry of ``bits`` whose key is in its name."""
    return all(parse_urtq_format_name(fmt, allow_v11=allows_v11(plan)) == next((b for part, b in bits.items() if part in name), None) for name, fmt in assignment.items())


def lock_dense(schedule, bits):
    """The schedule with the dense units at the rates of the measured envelope. The plan and its pool keep their full menus."""
    blocks = []
    for menu in schedule["blocks"]:
        unit = next(iter(menu[0]["assignment"]))
        if schedule["units"][unit]["structure"] == "dense":
            menu = [o for o in menu if _has_rates(o["assignment"], bits, schedule)]
            require(menu, f"{unit}: no admitted cell has the locked dense rate of {bits}. Another mix needs experimental_dense_mix, and is no release")
        blocks.append(menu)
    return schedule | dict(blocks=blocks)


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
    require(all(type(spec.get(k, False)) is bool for k in ("uniform_repair_next_rung", "experimental_dense_mix")), "uniform_repair_next_rung and experimental_dense_mix are true or false")
    require(spec.get("runtime") in (None, PQX_RUNTIME), f"unknown PQX runtime {spec.get('runtime')!r}")
    config = TieredDPConfig(tuple(spec["tier_rungs"]), min_rung_q256=spec["min_rung_q256"], prior_beta=0)
    for rung in config.tier_rungs:
        _format(rung, plan)
    targets, uniform, topology = spec["target_rungs"], spec.get("uniform_rungs", []), plan["release_topology"]
    require(len(set(targets)) == len(targets) and len(set(uniform)) == len(uniform) and set(uniform) <= set(config.tier_rungs),
            "duplicate targets, or a uniform rung outside tier_rungs")
    budget = rank_budget(spec, plan, memory)
    check_rungs({*targets, *uniform}, budget[2], topology)
    require(topology in memory["envelopes"] or not spec.get("experimental_dense_mix"), f"{topology}: no envelope locks a dense mix, so no other mix is an experiment")
    return config, budget


def planned_arms(spec, plan, memory, schedule):
    """``(summary, rows, schedule of an arm by name)`` from the pinned inputs alone: the summary with the refused arms, and what each arm to solve is."""
    config, (caps, outside, row) = check_inputs(spec, plan, memory)
    targets, uniform, topology, experimental = spec["target_rungs"], spec.get("uniform_rungs", []), plan["release_topology"], spec.get("experimental_dense_mix", False)
    info, envelope = pqx_schedule_info(schedule), memory["envelopes"].get(topology)
    require(allows_v11(plan) == allows_v11(schedule), "quarter-rate capability differs from the plan")
    runtime = (pqx_runtime.identity_v2() if allows_v11(plan) else pqx_runtime.identity()) if spec.get("runtime") else None
    if row is None:
        # No two-Spark measurement exists. Charge at least the corresponding TP1 reserve and runtime buffers per rank.
        tp1 = memory["envelopes"]["tp1"]
        reference = next((r for r in tp1["contexts"] if r["tokens"] >= spec["context_tokens"]), None)
        require(reference is not None, f"{topology}: no reserve floor for this context")
        floor = reference["reserve_bytes"] + tp1["runtime_buffer_bytes"]
        require(not runtime or spec["reserve_bytes"] >= floor, f"{topology}: reserve_bytes must be at least {floor} per rank")
    experts, owners, menus, cells = routed_menus(schedule, info, config.tier_rungs)
    has_lookups = any(u["structure"] in LOOKUP_STRUCTURES for u in info.units.values())
    losses, available = tier_table(cells, len(experts), config.tier_rungs, ("gate", "up", "down") if info.gated else ("up", "down"))
    arms = {f"tier-{t}": picks for t, (picks, _) in zip(targets, solve_owner_tiers(losses, available, owners, targets, config))}
    summary = dict(schema=SUMMARY_SCHEMA, inputs={k: v for k, v in spec.items() if k != "workers"}, runtime=runtime, resident_caps=list(caps), experts=len(experts),
                   common_rung="gate, up and down of an expert", bytes_outside_weights=[n + memory["free_floor_bytes"] for n in outside],
                   envelope=row and envelope | dict(contexts=[row]), deployment=deployment(spec, topology, memory),
                   escaped_expert_rungs={str(q): int(n) for q, n in zip(config.tier_rungs, (~available).sum(0))}, arms={})
    facts, refused, escapes = {}, summary["arms"], schedule.get("row_collapse_escapes", {})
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
    for name, picks in arms.items():
        mean = Fraction(sum(picks), len(picks))
        rows[name] = dict(use=arm_use(name, mean, row, experimental=experimental or has_lookups, runtime=runtime), routed_mean_bpw=str(mean / 256),
                          tier_counts={str(q): n for q, n in sorted(Counter(picks).items())}, **facts.get(name, {}))
        if row is None:
            rows[name].update(memory_basis="UNMEASURED", reserve_bytes=spec["reserve_bytes"], reserve_floor_bytes=floor,
                              reserve_basis="tp1_reserve_plus_runtime_buffers", mem_available_basis="minimum_across_hosts")
        else:
            rows[name]["memory_basis"] = "MEASURED" if row["basis"] == "MEASURED" and mean <= max(row["measured_q256"]) else "PROJECTED"
            if mean > limit:  # A repair lifts the mean above the uniform rate that ``check_rungs`` admitted.
                refused[name] = rows.pop(name) | dict(status="refused_control_rate", highest_control_bpw=str(Fraction(limit, 256)))
    if envelope and not experimental:
        schedule = lock_dense(schedule, envelope["dense_bits"])
    return summary, rows, lambda name: pin_routed_rungs(schedule, experts, menus, arms[name])


def release_memory(plan):
    return detect_profile(plan["model"], config={k: plan[k] for k in ("model_type", "architectures")}).release().memory


def _case(root, ref, summary):
    """The inputs of the exact solver for one arm."""
    return dict(receipt=None, expected_scope=None, lane="pqx", schedule=pin(root, ref), workload=decode_workload(),
                caps=WorkloadCaps(None, tuple(summary["resident_caps"]), None, None), objective="workload_ms", goal="optimum")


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
        return name, _case(output, ref, summary)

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
    host with ``required_mem_available_bytes``. ``dense_mix`` says if the dense units have the rates of the measured envelope."""
    if not document["points"]:
        return dict(status=document["status"], refusal=document["first_refusal"])
    point, = document["points"]
    components = extract_component_choices(point["assignment"], plan["units"])
    tied_wire = sum(pqx_lookup_bytes(n, plan["units"][n], fmt, plan.get("unified_memory")).disk_bytes
                    for n, fmt in components.get("embed_tokens", {}).items() if plan["units"][n].get("tied"))
    bpp = Fraction(8 * (point["wire_bytes"] - point["breakdown"]["fixed_wire"] - tied_wire), plan["quantizable_params"])
    envelope = summary["envelope"]
    dense = {name: fmt for name, fmt in point["assignment"].items() if plan["units"][name]["structure"] == "dense"}
    return dict(status=document["status"], loss=point["loss"], loss_scale=document["loss_scale"], wire_bytes=point["wire_bytes"],
                resident_by_rank=point["resident_by_rank"], bpp=str(bpp), payload_bpp=float(bpp), dense_mix="envelope" if envelope and _has_rates(dense, envelope["dense_bits"], plan) else "other",
                required_mem_available_bytes=[a + b for a, b in zip(point["resident_by_rank"], summary["bytes_outside_weights"], strict=True)],
                **components)


def verify_arm(summary, root, plan, name):
    """``(summary row, assignment)`` of a solved arm, after everything that the summary says about it is derived again from the pinned prices.

    The arms are planned again, the schedule of the arm must be the planned one, a fresh solve must give the frontier document, and the assignment and the replay
    proposal must be those of its one point. So a summary, an assignment or a use that differs from the solve is refused, also under a new pin."""
    want, rows, arm_schedule = planned_arms(summary["inputs"], plan, release_memory(plan), read_pin(root, read_pin(root, summary["prices"])["schedule"]))
    plain = lambda doc: campaign_json(codec.encoded(doc))
    require(all(summary.get(k) == v for k, v in plain(want).items() if k != "arms"), "the summary differs from the arms that its inputs plan")
    arm = summary["arms"][name]
    require(name in rows and codec.sha256(arm_schedule(name)) == arm["schedule"]["sha256"], f"arm {name}: another schedule than the planned one")
    raw, digest = pinned_bytes(root, arm["frontier"]), arm["frontier"]["sha256"]
    document = campaign_json(raw)
    replay_pareto_v2(document, raw, digest, point_id=None, **_case(root, arm["schedule"], want))
    point, = document["points"]
    require(arm["points"].keys() == {point["point_id"]}, f"arm {name}: another point than that of its frontier")
    files = arm["points"][point["point_id"]]
    require(read_pin(root, files["assignment"]) == point["assignment"], f"arm {name}: the assignment is not that of the solved point")
    require(pinned_bytes(root, files["proposal"]) == replay_proposal_bytes(document, point, digest), f"arm {name}: the replay proposal is not that of the solved point")
    require(arm == plain(rows[name] | {k: arm[k] for k in ("schedule", "frontier", "points")} | arm_result(document, plan, want)), f"arm {name}: the summary row differs from its solve")
    return arm, point["assignment"]
