"""PACT over a PQX campaign: exact tiers for the routed experts, then the exact solver for everything else.

Each arm fixes one rung for every routed expert. A tier arm takes the rungs from the DP of ``pact_routed_tiered_dp``: its mean rate is the
target on each rank. A uniform arm is a control, and a repaired one is a separate arm that the spec asks for. The arm keeps the full menus of the dense units, so ``solve_pact_v2`` spends the rest of
the rank caps on them and reconciles every byte. An arm that selects an escaped cell, or that does not fit, is recorded and has no result.
Prices come only from a pool that a pinned decision record approves (``pqx_b2_pool``). A topology with a measured memory envelope in the model
profile takes its reserve and its routed rates from there."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import partial

from .digests import DIRECT_ASCII_STRICT as codec
from .io_engine import ordered_process_map
from .model_profiles import detect_profile
from .pact_campaign_io import campaign_json, pin, pinned_bytes, read_pin, require, write
from .pact_campaign_prices import assemble_pqx_prices
from .pact_routed_tiered_dp import TieredDPConfig, solve_owner_tiers, tier_table
from .pact_v2_binder import WorkloadCaps, decode_workload, solve_and_publish_v2
from .pqx_b2_pool import pool_prices
from .pqx_schedule import pqx_schedule_info
from .pqx_spec import pqx_owner_ranks
from .pqx_topology import check_roster
from .urtq_names import format_urtq_name, parse_urtq_format_name

SUMMARY_SCHEMA = "prismaquant.pqx_tiered_frontier.v1"
_FIELDS = {"lane", "plan_inputs", "topology", "b2_pool", "tier_rungs", "min_rung_q256", "target_rungs", "uniform_rungs", "uniform_repair_next_rung",
           "mem_available_bytes", "admission_limit_bytes", "reserve_bytes", "context_tokens", "sequences", "runtime", "workers"}


def _format(rung):
    return format_urtq_name(rung // 256 if rung % 256 == 0 else rung / 256)


def rank_budget(spec, plan, memory):
    """``(weight cap of each rank, bytes outside the weights of each rank, envelope row)``.

    A host gives the memory that it has available before the start, less the free floor and within a tighter admission limit. The KV and the reserve
    come off once. A topology with a measured envelope takes both from its row, the first one that holds the context: the reserve there
    is the measured one, which includes the MoE workspace, and the runtime buffers of vLLM are weights that no plan holds. Any other
    topology states its reserve."""
    topology, given = plan["release_topology"], {k: spec[k] for k in ("mem_available_bytes", "admission_limit_bytes", "reserve_bytes", "context_tokens", "sequences") if k in spec}
    require({"mem_available_bytes", "context_tokens", "sequences"} <= given.keys() and all(type(n) is int and n > 0 for n in given.values()),
            f"a PQX budget needs positive integers for the available memory, the context and the sequences: {given}")
    limit, envelope = min(given["mem_available_bytes"] - memory["free_floor_bytes"], given.get("admission_limit_bytes", given["mem_available_bytes"])), memory["envelopes"].get(topology)
    context, sequences, row = given["context_tokens"], given["sequences"], None
    require(("reserve_bytes" in given) != bool(envelope), f"{topology}: a measured envelope sets the reserve, and any other topology must state it")
    if envelope:
        row = next((r for r in envelope["contexts"] if r["tokens"] >= context), None)
        require(row is not None and sequences == envelope["sequences"], f"{topology}: {sequences} sequences of {context} tokens are outside the measured envelope")
        outside = [row["kv_bytes"] + row["reserve_bytes"] + envelope["runtime_buffer_bytes"]]
    else:
        outside = [given["reserve_bytes"] + context * token + sequences * window
                   for token, window in zip(plan["kv"]["bytes_per_context_token"], plan["kv"]["window_bytes_per_sequence"], strict=True)]
    caps = tuple(limit - n for n in outside)
    require(min(caps) > 0, f"no weight bytes remain on a rank: {caps}")
    return caps, outside, row


def check_rungs(rungs, row, topology):
    """An envelope row has the highest routed mean of a release, and at most one mean above it, for a control only."""
    if row is not None:
        bad = sorted(q for q in rungs if q > row["max_routed_q256"] and q != row.get("control_q256"))
        require(not bad, f"{topology}: routed means {bad} are outside the envelope at {row['tokens']} tokens")


def price_campaign(spec, base, output, plan):
    """``(pin of prices.json, schedule)``. The output gets the topology and the costs, so the price inputs have one root."""
    menus = pinned_bytes(base, spec["topology"])
    check_roster(plan, campaign_json(menus))
    costs = pool_prices(base, spec["b2_pool"], plan, spec["plan_inputs"]["sha256"], spec.get("workers"))
    refs = dict(topology=write(output, "topology.json", menus), sensitivity=[write(output, "sensitivity.json", codec.encoded(costs))])
    ref = assemble_pqx_prices(plan | refs | {k: spec[k] for k in ("runtime",) if k in spec}, output, output)
    return ref, read_pin(output, read_pin(output, ref)["schedule"])


def routed_menus(schedule, info, rungs):
    """``(experts, owners, menus, cells)``: the price cells of every routed expert at the tier rungs, for ``tier_table``."""
    escapes, menus, rung_of = schedule.get("row_collapse_escapes", {}), defaultdict(list), {_format(q): q for q in rungs}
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


def pin_routed_rungs(schedule, experts, menus, rungs):
    """The schedule with one option for each expert stack: every expert at its rung. Dense menus stay."""
    stacks, names = {}, {q: _format(q) for q in set(rungs)}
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


def solve_tiers(spec, base, output, publish):
    """Price the campaign, solve each arm and write ``tiered_frontier.json``. ``publish(name, document, root=, inputs=)`` writes the files of a
    solved arm. Pool units and arms run on ``workers`` processes, by default one for each CPU. No output byte depends on their number."""
    require(spec.keys() <= _FIELDS, f"unsupported PQX solve fields {sorted(spec.keys() - _FIELDS)}")
    workers = spec.get("workers")
    require(workers is None or type(workers) is int and workers > 0, "PQX solve workers")
    config = TieredDPConfig(tuple(spec["tier_rungs"]), min_rung_q256=spec["min_rung_q256"], prior_beta=0)
    targets, uniform = spec["target_rungs"], spec.get("uniform_rungs", [])
    require(len(set(targets)) == len(targets) and len(set(uniform)) == len(uniform) and set(uniform) <= set(config.tier_rungs),
            "duplicate targets, or a uniform rung outside tier_rungs")
    plan = read_pin(base, spec["plan_inputs"])
    memory = detect_profile(plan["model"], config={k: plan[k] for k in ("model_type", "architectures")}).release().memory
    caps, outside, row = rank_budget(spec, plan, memory)
    check_rungs({*targets, *uniform}, row, plan["release_topology"])
    prices, schedule = price_campaign(spec, base, output, plan)
    info = pqx_schedule_info(schedule)
    experts, owners, menus, cells = routed_menus(schedule, info, config.tier_rungs)
    losses, available = tier_table(cells, len(experts), config.tier_rungs, ("gate", "up", "down") if info.gated else ("up", "down"))
    arms = {f"tier-{t}": picks for t, (picks, _) in zip(targets, solve_owner_tiers(losses, available, owners, targets, config))}
    floor, envelope = memory["free_floor_bytes"], memory["envelopes"].get(plan["release_topology"])
    summary = dict(schema=SUMMARY_SCHEMA, inputs={k: v for k, v in spec.items() if k != "workers"}, prices=prices, resident_caps=list(caps), experts=len(experts), common_rung="gate, up and down of an expert",
                   bytes_outside_weights=[n + floor for n in outside], envelope=row and envelope | dict(contexts=[row]),
                   escaped_expert_rungs={str(q): int(n) for q, n in zip(config.tier_rungs, (~available).sum(0))}, arms={})
    repair, facts, escapes = spec.get("uniform_repair_next_rung", False), {}, schedule.get("row_collapse_escapes", {})
    require(type(repair) is bool, "uniform_repair_next_rung is true or false")
    for q in uniform:
        column = config.tier_rungs.index(q)
        escaped = (~available[:, column]).nonzero()[0].tolist()
        if not escaped:
            arms[f"uniform-{q}"] = (q,) * len(experts)
        else:
            summary["arms"][f"uniform-{q}"] = dict(status="refused_escaped_cells", experts=[list(experts[e]) for e in escaped])
        if repair:
            picks, stuck = repair_uniform(available, column, config.tier_rungs)
            if stuck:
                summary["arms"][f"uniform-{q}-repaired"] = dict(status="refused_no_higher_rung", experts=[list(experts[e]) for e in stuck])
                continue
            arms[f"uniform-{q}-repaired"] = picks
            facts[f"uniform-{q}-repaired"] = dict(repaired_expert_count=len(escaped), repaired_experts=[dict(expert=list(experts[e]), rung=picks[e]) for e in escaped],
                                                  repaired_cells=[[m, _format(q)] for e in escaped for members, _ in menus[experts[e]] for m in members if _format(q) in escapes.get(m, ())])

    def case(item):
        name, rungs = item
        ref = write(output, f"{name}/schedule.json", codec.encoded(pin_routed_rungs(schedule, experts, menus, rungs)))
        mean = Fraction(sum(rungs), len(rungs))
        summary["arms"][name] = dict(use="release" if name.startswith("tier-") and (row is None or mean <= row["max_routed_q256"]) else "control",
                                     routed_mean_bpw=str(mean / 256), schedule=ref, **facts.get(name, {}),
                                     tier_counts={str(q): n for q, n in sorted(Counter(rungs).items())})
        return name, dict(receipt=None, expected_scope=None, lane="pqx", schedule=pin(output, ref), workload=decode_workload(),
                          caps=WorkloadCaps(None, caps, None, None), objective="workload_ms", goal="optimum")

    for name, document, files in ordered_process_map(partial(_solve_arm, output, publish), map(case, arms.items()), workers):
        summary["arms"][name] |= arm_result(document, plan, summary) | files
    write(output, "tiered_frontier.json", codec.encoded(summary))


def _solve_arm(output, publish, case):
    """``(name, frontier document, pins of the files)`` of one arm, in a worker process."""
    name, inputs = case
    document = solve_and_publish_v2(**inputs)
    return name, document, publish(name, document, root=output, inputs=inputs)[1] if document["points"] else {}


def arm_result(document, plan, summary):
    """The summary row of one solved arm. ``bpp`` counts the stored planes and scales of the quantizable parameters, and is exact. The arm fits a
    host with ``required_mem_available_bytes``. ``dense_mix`` says if the dense units have the rates of the measured envelope."""
    if not document["points"]:
        return dict(status=document["status"], refusal=document["first_refusal"])
    point, = document["points"]
    bpp = Fraction(8 * (point["wire_bytes"] - point["breakdown"]["fixed_wire"]), plan["quantizable_params"])
    bits = summary["envelope"] and summary["envelope"]["dense_bits"]
    locked = bits and all(parse_urtq_format_name(fmt) == next(b for part, b in bits.items() if part in name)
                          for name, fmt in point["assignment"].items() if plan["units"][name]["structure"] == "dense")
    return dict(status=document["status"], loss=point["loss"], loss_scale=document["loss_scale"], wire_bytes=point["wire_bytes"],
                resident_by_rank=point["resident_by_rank"], bpp=str(bpp), payload_bpp=float(bpp), dense_mix="envelope" if locked else "other",
                required_mem_available_bytes=[a + b for a, b in zip(point["resident_by_rank"], summary["bytes_outside_weights"], strict=True)])
