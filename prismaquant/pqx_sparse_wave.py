"""Plan one selective routed refinement and solve the admitted menu on the fleet DAG."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, fsum, isfinite, sqrt
from pathlib import Path

import numpy as np

from . import pact_sparse_select as select, pact_routed_tiered_dp as dp, pqx_dsv41_sparse as layout
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .pact_campaign_io import campaign_label
from .pqx_dsv41_pool import check, encode_dsv41_json, load_dsv41_json, menu_of, need, plan_allows_v11, routed_format
from .pqx_sparse_fit import fit_sparse_pool

POLICY = "prismaquant.dsv41_sparse_policy.v1"
MX_MOE_PASS_ROWS = 2048  # vllm-pqx e0754af82, runtime_contract.py
URTQ = "URTQ1"


def read_policy(ref, file_pin, execution):
    """Resolve one named routed solve in a pinned PQX replay. The outer DAG owns execution."""
    def load(pin, base, name):
        path = file_pin(pin, name, base)
        return load_dsv41_json(**path)[0], Path(path["path"]).parent

    policy, root = load(ref, Path(), "sparse_policy")
    check.exact_mapping(policy, keys={"schema", "plan_sha256", "max_pairs", "replay"} | ({"mxl1"} & policy.keys()), where="sparse policy")
    need(policy["schema"] == POLICY, "unknown sparse policy")
    check.sha256(policy["plan_sha256"], where="initial plan")
    check.integer(policy["max_pairs"], where="max_pairs", minimum=1)
    replay, base = load(policy["replay"], root, "replay")
    need(replay.keys() == {"schema", "execution", "solve"} and replay["schema"] == "prismaquant.pqx_replay.v1"
         and isinstance(replay["solve"], dict) and len(replay["solve"]) == 1, "expected one named PQX replay solve")
    profile = check.mapping(replay["execution"], where="replay execution")
    need("resources" in profile and profile.keys() <= {"resources", "commit", "python", "max_concurrent", "max_retries",
         "max_concurrent_per_placement", "host_eligibility", "host_yield_threshold"}
         and all(k in execution and codec.encoded(v) == codec.encoded(execution[k]) for k, v in profile.items()),
         "replay execution differs from the fleet recipe")
    (label, pin), = replay["solve"].items()
    solve, base = load(pin, base, "solve")
    required = {"lane", "plan_inputs", "tier_rungs", "min_rung_q256", "target_rungs", "admission_limit_bytes"}
    need(required <= solve.keys() <= required | {"routing_prior_beta", "flip_mu"} and solve["lane"] == "pqx",
         "invalid sparse PQX solve fields")
    solve["plan_inputs"] = file_pin(solve["plan_inputs"], "plan_inputs", base)
    return dict(policy, solve=solve, name=campaign_label(label), solve_sha256=pin["sha256"])


def _degree(topology):
    need(topology in ("tp1", "tp2"), "sparse solve needs TP1 or TP2 with EP=1 and PP=1")
    return 1 if topology == "tp1" else 2


def check_release(release, plan, evidence):
    """Bind each logical unit to the source, slice and full menu of the physical pool."""
    from .pqx_topology import pool_roster_sha256

    _degree(release["release_topology"])
    sources, experts = release["source_keys"].keys(), release["expert_units"].keys()
    need(sources.isdisjoint(experts) and sources | experts == release["units"].keys(), "inconsistent release roster")
    menus = {}
    for name in release["units"]:
        block, routed, _ = name.partition(".experts.")
        block = block + ".experts" if routed else name
        if block not in menus:
            rates = menu_of("head" if name == "lm_head" else name, plan["menus"])
            menus[block] = [routed_format(plan if routed else {}, r, allow_v11=plan_allows_v11(plan)) for r in sorted(rates)]
    roster = pool_roster_sha256(
        *(release[k] for k in ("config_sha256", "index_sha256", "units", "source_keys", "source_rows", "expert_units")), menus)
    need(roster == release["roster_sha256"] == evidence["roster_sha256"]
         and all(release[k] == evidence[k] for k in ("config_sha256", "index_sha256")),
         "wave solve plan differs from the checkpoint or roster")


def validate_policy(policy, plan):
    solve = policy["solve"]
    need(bytes_sha256hex(encode_dsv41_json(plan)) == policy["plan_sha256"] and layout.is_sparse_plan(plan),
         "sparse policy plan digest differs from the initial plan")
    release, _ = load_dsv41_json(**solve["plan_inputs"])
    _degree(release["release_topology"])
    config = dp.TieredDPConfig(tuple(solve["tier_rungs"]), solve["min_rung_q256"])
    need(list(config.tier_rungs) == plan["waves"][0]["tier_rungs"], "solve rungs differ from the panel")
    targets = solve["target_rungs"]
    need(isinstance(targets, list) and targets and all(type(t) is int and config.tier_rungs[0] <= t <= config.tier_rungs[-1]
         for t in targets) and len(set(targets)) == len(targets), "invalid sparse targets")
    check.integer(solve["admission_limit_bytes"], where="admission_limit_bytes", minimum=1)
    dp.pooled_objective(solve)
    if "routing_prior_beta" in solve:
        beta = solve["routing_prior_beta"]
        need(type(beta) in (float, int) and 0 < beta < 1, "invalid routing_prior_beta")
    if "mxl1" in policy:
        curve = check.mapping(policy["mxl1"], where="MXL1 distortion curve")
        need(curve and all(plan["waves"][0]["codec_family"].get(q) == URTQ and type(d) in (float, int) and isfinite(d) and d > 0
                           for q, d in curve.items()), "invalid MXL1 distortion curve")


def _paired_distortion(menu, rates, distortion):
    """Keep the least favorable span ratio. Compare only complete measured URTQ1 triples."""
    adjusted = distortion.copy()
    for i, low in menu.items():
        for j, high in menu.items():
            if rates[j] > rates[i] and all(a < b for a, b in zip(low, high, strict=True)):
                adjusted[i] = min(adjusted[i], distortion[j] * max(a / b for a, b in zip(low, high, strict=True)))
    return adjusted


def _sparse_rate_menu(doc, prices, policy, planning, *, research=False):
    """Pool URTQ1 sensitivity across rates. Preserve fitted MXL1 prices and separate research arms."""
    surface = prices.surface
    plan = doc["sparse_evidence"]["seal"]["plan"]
    rungs, families = surface.tier_rungs, plan["waves"][0]["codec_family"]
    objective = dp.pooled_objective(policy["solve"])
    encoded = {q: f for q, f in families.items() if f != layout.NATIVE_MXFP4}
    need(encoded == plan.get("codec_family", dict.fromkeys(encoded, URTQ)), "unsupported sparse encoder family")
    distortion = np.array([dp.rate_distortion(layout.rate(q)) if str(q) in encoded else 0. for q in rungs])
    formats = {i: routed_format(plan, layout.rate(q), allow_v11=plan_allows_v11(plan))
               for i, q in enumerate(rungs) if distortion[i]}
    family = np.array([families[str(q)] for q in rungs])
    cubic = [i for i in formats if family[i] == URTQ]
    lattice = family == "MXL1"
    need(cubic or not objective, "flip_mu needs a URTQ1 rung")
    skip = {(u["layer"], e, q) for wave in plan["waves"] for u in wave["units"] for e, q in u["fill_cells"]}
    rows, masks, codecs, exposures = [], [], [], []
    for layer in surface.layers:
        stack = f"layers.{layer}.ffn.experts"
        per_projection = np.asarray(doc["routing_evidence"]["stacks"][stack]["span_exposure"]).sum(axis=1)
        visits = per_projection.sum(axis=0)
        visits = visits / (visits.sum() * len(surface.layers))
        beta = surface.routing_prior_beta
        adjusted = (1 - beta) * per_projection + beta * per_projection.mean(axis=1, keepdims=True)
        states = np.asarray(plan["cell_states"][str(layer)])
        for e, weight in enumerate(visits):
            allowed = prices.available_mask[layer][e].copy()
            if planning:
                missing = states[e] == layout.MISSING
                for i in np.flatnonzero(~missing & ~allowed):
                    missing[:i] &= family[:i] != family[i]
                allowed |= missing
            costs = sum((v[e] * prices.theta[layer][e]) * shape
                        for v, shape in zip(adjusted, surface.s_tilde[layer], strict=True))
            labels = family.tolist()
            if objective or research:
                paired = {}
                for i, fmt in formats.items():
                    if labels[i] == URTQ and prices.available_mask[layer][e, i] and (layer, e, rungs[i]) not in skip:
                        spans = (doc["per_unit"][f"{stack}.{e}.w{w}"][fmt]["span_b2"] for w in (2, 1, 3))
                        paired[i] = tuple(map(fsum, zip(*spans, strict=True)))
                # Each projection pools its own admitted observations. A rejected peer cannot erase those observations.
                levels = []
                for p in range(len(surface.projections)):
                    valid = [i for i in cubic if np.isfinite(prices.observed_b2[layer][p, e, i])
                             and (layer, e, rungs[i]) not in skip] or cubic
                    shapes = surface.s_tilde[layer][p]
                    sensitivity = adjusted[p, e] * prices.theta[layer][e]
                    levels.append(fsum(sensitivity * shapes[i] / distortion[i] for i in valid) / len(valid))
                level = fsum(levels)
                flip = objective["mu"] * weight if objective else 0.
                if objective:
                    pooled = level * _paired_distortion(paired, rungs, distortion) + flip * distortion
                    if lattice.any():
                        need(not flip or level > 0, "MXL1 flip cost needs positive URTQ1 sensitivity")
                        pooled[lattice] = costs[lattice] * (1 + flip / level if flip else 1)
                    costs = pooled
                if research and prices.available_mask[layer][e].any():
                    for q, d in policy.get("mxl1", {}).items():
                        i = rungs.index(int(q))
                        alternative = (level + flip) * d
                        if alternative < costs[i] or not allowed[i]:
                            costs[i], labels[i], allowed[i] = alternative, "MXL1", True
            need(np.isfinite(costs).all() and (costs >= 0).all(), "invalid sparse objective")
            rows.append(costs)
            masks.append(allowed)
            codecs.append(labels)
            exposures.append(weight)
    return np.array(rows), np.array(masks), codecs, exposures


def _mx_workspace(hidden, width, top_k, ranks):
    """vllm-pqx e0754af82 ops._mx_moe_pass. Reserve the largest live projection scratch, in bytes."""
    check.integer(top_k, where="experts_per_token", minimum=1, maximum=32)
    need(width % ranks == 0, "uneven MX intermediate shard")
    slots = MX_MOE_PASS_ROWS * top_k
    h, i = slots * hidden, slots * (width // ranks)
    # FP32 terms plus the larger of repeated BF16 inputs, gate/up + three FP32
    # temporaries, or gate/up + act + BF16 mid + two FP32 reduction rows.
    return 4 * h + max(2 * h, 24 * i, 18 * i + 8 * MX_MOE_PASS_ROWS * hidden)


@dataclass(frozen=True)
class _RankBudget:
    cap: int
    rungs: tuple
    payload: np.ndarray  # expert × rung × rank

    def used(self, picks):
        return self.payload[np.arange(len(picks)), [self.rungs.index(q) for q in picks]].sum(axis=0)

    def fit(self, losses, mask, limit, *, available=None):
        """The rate optimum exceeded a rank cap. Solve all independent constraints with exact PACT."""
        from .pact_exact_v2 import solve_additive_blocks

        # The first additive coordinate is total Q256. The others are local bytes.
        caps = (limit, *([self.cap] * self.payload.shape[-1]))
        # A missing pair costs more than the largest possible loss difference.
        charge = 1 + sum(map(Fraction, losses.max(axis=1))) if available is not None else 0
        blocks = []
        for row, choices in enumerate(mask):
            options = []
            for j in np.flatnonzero(choices):
                loss = Fraction(losses[row, j])
                if available is not None and not available[row, j]:
                    loss += charge
                q = self.rungs[j]
                options.append((((str(row), str(q)),), loss, (q, *self.payload[row, j].tolist())))
            blocks.append(options)
        solution = solve_additive_blocks(blocks, (0,) * len(caps), caps, "dsv41_sparse_rank_budget")
        need(solution, "no sparse assignment fits the mean rate and each rank budget")
        picks = tuple(int(solution[str(row)]) for row in range(len(blocks)))
        need(sum(picks) <= limit and max(self.used(picks)) <= self.cap, "sparse assignment exceeds budget")
        return picks


def _rank_budget(doc, plan, rungs, ranks, cap, bytes_per_q):
    """Read local MXL1 inventories from verified cells. Bound each missing plane by all-exception pages."""
    from .mxl1 import linear_bytes
    from .pqx_topology import mxl1_rank_bytes

    n = plan["layers"] * plan["experts"]
    payload = np.empty((n, len(rungs), ranks), dtype=np.int64)
    for j, q in enumerate(rungs):
        if plan["codec_family"].get(str(q)) != "MXL1":
            payload[:, j] = ceil(q * bytes_per_q)
            continue
        rate = layout.rate(q)
        fmt = routed_format(plan, rate)
        payload[:, j] = 0
        for row in range(n):
            layer, expert = divmod(row, plan["experts"])
            for w in (1, 2, 3):
                menu = doc["per_unit"][f"layers.{layer}.ffn.experts.{expert}.w{w}"]
                out, k = next(iter(menu.values()))["shape"]
                if fmt in menu:
                    unit = dict(in_features=k, out_features=out, structure="routed_moe", mxl1=menu[fmt]["mxl1"])
                    if ranks == 2:
                        unit["tp_axis"] = "row" if w == 2 else "column"
                    payload[row, j] += mxl1_rank_bytes(unit, rate, range(ranks))[1]
                else:
                    k, out = (k // ranks, out) if w == 2 else (k, out // ranks)
                    need(out % 32 == 0, "invalid local MXL1 routed width")
                    payload[row, j] += linear_bytes(k, out, rate, span=27, exceptions=k * out // 512).routed_bytes
    return _RankBudget(cap, tuple(rungs), payload)


def _sparse_limits(doc, plan, solve, topology, top_k):
    """All triples have equal parameter counts. Their nominal payload is a lower bound on each rank."""
    ranks = _degree(topology)
    width, hidden = next(iter(doc["per_unit"]["layers.0.ffn.experts.0.w1"].values()))["shape"]
    for leaf, menu in doc["per_unit"].items():
        if ".experts." in leaf:
            expected = [hidden, width] if leaf.endswith(".w2") else [width, hidden]
            need(next(iter(menu.values()))["shape"] == expected, "inconsistent routed projection shape")
    reserve = _mx_workspace(hidden, width, top_k, ranks) if layout.has_native(plan) else 0
    cap = solve["admission_limit_bytes"] - reserve
    params = 3 * width * hidden
    n = plan["layers"] * plan["experts"]
    upper = cap * ranks * 2048 // params
    limits = {t: min(n * t, upper) for t in solve["target_rungs"]}
    need(min(limits.values()) >= n * solve["tier_rungs"][0], "no sparse budget after MX workspace reserve")
    bytes_per_q = Fraction(params, 2048 * ranks)
    budget = None
    if "MXL1" in plan.get("codec_family", {}).values():
        need(width % ranks == 0, "uneven MXL1 intermediate shard")
        budget = _rank_budget(doc, plan, solve["tier_rungs"], ranks, cap, bytes_per_q)
    return limits, reserve, cap, bytes_per_q, budget


def _targets(losses, mask, solve, bounds):
    limits, reserve, cap, bytes_per_q, budget = bounds
    rungs = tuple(solve["tier_rungs"])
    step, _ = dp._tier_slots(rungs)
    n = len(losses)
    budgets = {t: (limit - n * rungs[0]) // step for t, limit in limits.items()}
    feasible = dp.pareto_rungs(losses, mask)
    need(feasible.any(1).all(), "expert has no admitted sparse rate")
    tables = dp.build_owner_tier_tables(losses, feasible, [0] * n, {0: max(budgets.values())},
                                        dp.TieredDPConfig(rungs, solve["min_rung_q256"]))
    for target, limit in budgets.items():
        curve = tables.curve(0, limit, limit)
        need(curve, f"no admitted solution under target R{target}")
        picks, loss = tables.backtrack({0: curve[0][0]})
        facts = dict(mx_workspace_bytes=reserve, payload_cap_bytes=cap)
        if budget is not None:
            if max(budget.used(picks)) > cap:
                # A higher rate can use fewer bytes across families. Restore all eligible choices.
                picks = budget.fit(losses, mask, n * target)
                loss = sum(Fraction(losses[i, rungs.index(q)]) for i, q in enumerate(picks))
            held = budget.used(picks).tolist()
            facts.update(payload_bytes_by_rank=held, payload_bytes=max(held))
        else:
            facts["payload_bytes"] = ceil(sum(picks) * bytes_per_q)
        yield target, picks, dict(facts, loss=str(loss))


def _reserve_sparse_rates(prices, plan, losses, mask, limit, budget):
    """Reserve the smallest number of real pairs that can satisfy every target."""
    rungs = prices.surface.tier_rungs
    # With equal-size triples, each expert can save at most the difference between
    # its cheapest admitted and cheapest possible rung. Largest savings first
    # therefore meets the tightest target with the minimum number of acquisitions.
    total, reserve, savings = 0, {}, []
    for row, possible in enumerate(mask):
        l, e = divmod(row, plan["experts"])
        available = np.flatnonzero(prices.available_mask[l][e])
        cheapest = rungs[np.flatnonzero(possible)[0]]
        if not available.size:
            reserve[l, e, cheapest] = "guard_fallback"
            total += cheapest
        else:
            low = rungs[available[0]]
            total += low
            if low > cheapest:
                savings.append((cheapest - low, losses[row, np.flatnonzero(possible)[0]] - losses[row, available[0]], (l, e, cheapest)))
    for delta, _, key in sorted(savings):
        if total <= limit:
            break
        reserve[key] = "feasibility"
        total += delta
    need(total <= limit and len(reserve) <= budget, "too few pairs to reach all sparse targets")
    return reserve, total


def _boundary(prices, plan, policy, losses, mask, codecs, exposure, targets, limit, budget=None):
    """Rank missing winners and their uncertain Pareto neighbors by loss at risk."""
    surface, scored = prices.surface, {}
    rungs = surface.tier_rungs
    reserve, total = _reserve_sparse_rates(prices, plan, losses, mask, limit, policy["max_pairs"])
    if budget is not None:
        available = np.vstack([prices.available_mask[l] for l in surface.layers])
        picks = [rungs[i] for i in available.argmax(axis=1)]
        for l, e, q in reserve:
            picks[l * plan["experts"] + e] = q
        if max(budget.used(picks)) > budget.cap:
            picks = budget.fit(losses, mask, limit, available=available)
            total = sum(picks)
            reserve = {(*divmod(row, plan["experts"]), q): "feasibility" if available[row].any() else "guard_fallback"
                       for row, q in enumerate(picks) if not available[row, rungs.index(q)]}
            need(len(reserve) <= policy["max_pairs"], "too few pairs to reach all sparse targets")
        used = budget.used(picks)
    mu = policy["solve"].get("flip_mu", 0.)
    pareto = dp.pareto_rungs(losses, mask)
    for _, picks, _ in targets:
        for row, q in enumerate(picks):
            layer, e = divmod(row, plan["experts"])
            winner = rungs.index(q)
            live = sorted(set(np.flatnonzero(pareto[row])) | {winner})
            pos = live.index(winner)
            for i in live[max(0, pos - 1):pos + 2]:
                rate = rungs[i]
                if plan["cell_states"][str(layer)][e][i] != layout.MISSING or codecs[row][i] not in (URTQ, "MXL1"):
                    continue
                variance = float(surface.var_log_s[layer][:, i].max())
                sampled = surface.sampled_ok[layer][:, i].all()
                uncertainty = min(1., sqrt(variance)) if sampled and isfinite(variance) else 1.
                winner = rate == q
                if not winner and (not uncertainty or plan["waves"][0]["price_mode"] == select.PRICE_MODE_FROZEN_RANK1):
                    continue
                risk = losses[row, i] * uncertainty
                if winner:
                    prior = losses[row, :i][np.isfinite(prices.planned_b2[layer][e, :i])]
                    risk += max(0., prior.min() - losses[row, i]) if prior.size else losses[row, i]
                # #6635 prioritizes L0–6 for acquisition. Early route flips can affect more downstream layers.
                if layer <= 6:
                    risk += mu * exposure[row] * dp.rate_distortion(layout.rate(rate))
                key = layer, e, rate
                scored[key] = max(scored.get(key, (False, 0.)), (winner, float(risk)))
    ordered = sorted(scored, key=lambda k: (not scored[k][0], -scored[k][1], k))

    # Spend spare Q256 on a winning guard escape when it costs no extra acquisition.
    fallback = {(l, e): q for (l, e, q), reason in reserve.items() if reason == "guard_fallback"}
    for l, e, q in ordered:
        if not scored[l, e, q][0] or (l, e) not in fallback:
            continue
        row = l * plan["experts"] + e
        low = fallback[l, e]
        if total + q - low <= limit:
            if budget is not None:
                delta = budget.payload[row, rungs.index(q)] - budget.payload[row, rungs.index(low)]
                if max(used + delta) > budget.cap:
                    continue
                used += delta
            del reserve[l, e, low]
            reserve[l, e, q] = "guard_fallback"
            del fallback[l, e]
            total += q - low
    wanted = dict(reserve)
    for key in ordered:
        wanted.setdefault(key, "winner" if scored[key][0] else "boundary")
    requested, selected = defaultdict(dict), Counter()
    for (l, e, q), reason in list(wanted.items())[:policy["max_pairs"]]:
        # The manifest calls a rate needed to meet the target a winner.
        requested[l][e, q] = "winner" if reason == "feasibility" else reason
        selected[reason] += 1
    counts = Counter(wanted.values())
    return requested, {k: dict(wanted=counts[k], selected=selected[k], dropped=counts[k] - selected[k])
                       for k in ("guard_fallback", "feasibility", "winner", "boundary")}


def _pack(plan, requested):
    w = plan["waves"][0]
    field = lambda k: {int(l): tuple(p[k]) for l, p in w["panel"].items()}
    panel = select.Wave0Panel(tuple(range(plan["layers"])), field("expert_ids"), field("certainty"), field("random"),
                              tuple(w["tier_rungs"]), tuple(w["anchor_rungs"]), w["panel_seed"])
    pack = dict(w["packer"], allow_fill=False)
    seconds = pack["seconds_per_expert_rung"]
    if isinstance(seconds, dict):
        pack["seconds_per_expert_rung"] = {int(k): v for k, v in seconds.items()}
    return select.build_selective_encode_manifest(
        wave=len(plan["waves"]), panel=panel, requested_cells_by_layer=requested, packer=select.PackerConfig(**pack),
        codec_family={int(q): f for q, f in w["codec_family"].items()}, price_mode=w["price_mode"], b2_probes=w["b2_probes"])


def sparse_frontier(doc, policy, topology, *, planning, experts_per_token=None):
    """Acquisition can interpolate. Final prices require all three admitted projections."""
    solve = policy["solve"]
    price_cells = select.estimate_sparse_prices if planning else select.build_executable_sparse_prices
    prices = fit_sparse_pool(doc, price_cells, solve.get("routing_prior_beta", dp.DEFAULT_ROUTING_PRIOR_BETA))
    plan = doc["sparse_evidence"]["seal"]["plan"]
    losses, mask, codecs, exposure = _sparse_rate_menu(doc, prices, policy, planning)
    bounds = _sparse_limits(doc, plan, solve, topology, experts_per_token)

    def arms(targets, labels):
        return {f"tier-{t}": dict(facts, assignments=[[labels[i][prices.surface.tier_rungs.index(q)], q]
                                                     for i, q in enumerate(picks)]) for t, picks, facts in targets}

    targets = list(_targets(losses, mask, solve, bounds))
    result = dict(schema="prismaquant.dsv41_sparse_selection.v1" if planning else "prismaquant.dsv41_sparse_solve.v1",
                  objective=dp.pooled_objective(solve), arms=arms(targets, codecs), topology=topology, policy_sha256=codec.sha256(policy),
                  plan_sha256=doc["evidence"]["bound"]["plan_sha256"], costs_sha256=doc.verified_sha256)
    if planning:
        requested, result["acquisitions"] = _boundary(prices, plan, policy, losses, mask, codecs, exposure, targets,
                                                       min(bounds[0].values()), bounds[-1])
        result["wave"] = _pack(plan, requested)
        if "mxl1" in policy:
            costs, allowed, labels, _ = _sparse_rate_menu(doc, prices, policy, planning, research=True)
            result["research_arms"] = arms(_targets(costs, allowed, solve, bounds), labels)
    return result


def derive_sparse_frontier(spec, decision):
    """Rebuild the selector or solve from the accepted receipts. No serialized prices authorize an option."""
    from . import pqx_b2_receipts as b2

    policy, receipts = spec["policy"], spec["receipts"]
    plan, plan_sha = load_dsv41_json(**spec["plan"])
    evidence = decision["evidence"]
    manifest, _ = load_dsv41_json(**spec["manifest"])
    release, release_sha = load_dsv41_json(**policy["solve"]["plan_inputs"])
    topology = release["release_topology"]
    check_release(release, plan, evidence)
    need(decision["plans"].get(topology) == release_sha, "another sparse solve plan")
    need(evidence["bound"]["plan_sha256"] == plan_sha and evidence["pool_manifest_sha256"] == spec["pool"]["sha256"]
         and Path(evidence["bound"]["pool"]) == Path(spec["pool"]["path"]).parent, "another sealed wave plan or pool")
    need(manifest["schema"] == "dsv41.b2_manifest.v2" and manifest["decision_sha256"] == spec["decision"]["sha256"]
         and manifest["receipts"] == {"b2_" + k: v["sha256"] for k, v in receipts.items()}, "another wave B2 manifest")
    targets = b2.draw_targets(Path(), spec["draw"], evidence)
    need(sum(targets) == manifest["active_targets"], "wave draw differs from sealed B2")
    # Bound the reader to the four CPU slots of a wave job. Small pools stay inline.
    workers = min(4, 1 + len(plan["units"]) // 64)
    scores = (load_dsv41_json(**receipts[k])[0] for k in sorted(receipts))
    doc = b2.pool_cost_document(release, release_sha, evidence["bound"]["pool"], scores, evidence, targets, workers=workers)
    planning = spec["op"] == "select"
    result = sparse_frontier(doc, policy, topology, planning=planning, experts_per_token=spec["experts_per_token"])
    result.update(inputs={k: spec[k] for k in ("decision", "manifest", "receipts", "plan", "pool")},
                  solve_sha256=policy["solve_sha256"])
    if not planning:
        return {"solve": result}
    wave = result.pop("wave")
    expanded = layout.rebuild_sparse_plan(plan, [*plan["waves"], wave]) if wave["units"] else plan
    result.update(wave_sha256=layout.manifest_sha256(wave), expanded_plan_sha256=bytes_sha256hex(encode_dsv41_json(expanded)))
    return dict(selection=result, wave=wave, plan=expanded)
