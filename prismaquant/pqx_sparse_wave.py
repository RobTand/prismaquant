"""Plan one selective routed refinement and solve the admitted menu on the fleet DAG."""
from collections import defaultdict
from fractions import Fraction
from math import ceil, fsum, isfinite, sqrt
from pathlib import Path

import numpy as np

from . import pact_sparse_select as select, pact_routed_tiered_dp as dp, pqx_dsv41_sparse as layout
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .pact_campaign_io import campaign_label
from .pqx_dsv41_pool import _fmt_name, check, encode_dsv41_json, load_dsv41_json, need, plan_allows_v11
from .pqx_sparse_fit import fit_sparse_pool

POLICY = "prismaquant.dsv41_sparse_policy.v1"
WORKSPACE = {"tp1": 930_000_000, "tp2": 590_000_000}  # MX passes of at most 2,048 tokens.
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


def validate_policy(policy, plan):
    solve = policy["solve"]
    need(bytes_sha256hex(encode_dsv41_json(plan)) == policy["plan_sha256"] and layout.is_sparse_plan(plan),
         "sparse policy plan digest differs from the initial plan")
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
        need(curve and all(q in map(str, config.tier_rungs) and type(d) in (float, int) and isfinite(d) and d > 0
                           for q, d in curve.items()), "invalid MXL1 distortion curve")


def _paired_distortion(menu, rates, distortion):
    """Keep the least favorable span ratio. Compare only complete measured URTQ1 triples."""
    adjusted = distortion.copy()
    for i, low in menu.items():
        for j, high in menu.items():
            if rates[j] > rates[i] and all(a < b for a, b in zip(low, high, strict=True)):
                adjusted[i] = min(adjusted[i], distortion[j] * max(a / b for a, b in zip(low, high, strict=True)))
    return adjusted


def _sparse_rate_menu(doc, prices, policy, planning):
    """Return one common rate per expert. A curve without a writer can compete only in acquisition."""
    surface = prices.surface
    plan = doc["sparse_evidence"]["seal"]["plan"]
    rungs, families = surface.tier_rungs, plan["waves"][0]["codec_family"]
    objective = dp.pooled_objective(policy["solve"])
    distortion = np.array([dp.rate_distortion(layout.rate(q)) if families[str(q)] == URTQ else 0. for q in rungs])
    formats = {i: _fmt_name(layout.rate(q), allow_v11=plan_allows_v11(plan)) for i, q in enumerate(rungs) if distortion[i]}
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
                allowed |= states[e] == layout.MISSING
            base = surface.frozen_planned_b2[layer][e]
            costs = np.where(prices.available_mask[layer][e], prices.planned_b2[layer][e], base)
            labels = [families[str(q)] for q in rungs]
            if objective or (planning and "mxl1" in policy):
                paired = {}
                for i, fmt in formats.items():
                    if prices.available_mask[layer][e, i] and (layer, e, rungs[i]) not in skip:
                        spans = (doc["per_unit"][f"{stack}.{e}.w{w}"][fmt]["span_b2"] for w in (2, 1, 3))
                        paired[i] = tuple(map(fsum, zip(*spans, strict=True)))
                # Each projection pools its own admitted observations. A rejected peer cannot erase those observations.
                levels = []
                for p in range(len(surface.projections)):
                    valid = [i for i in formats if np.isfinite(prices.observed_b2[layer][p, e, i])
                             and (layer, e, rungs[i]) not in skip] or formats
                    shapes = surface.s_tilde[layer][p]
                    sensitivity = adjusted[p, e] * prices.theta[layer][e]
                    levels.append(fsum(sensitivity * shapes[i] / distortion[i] for i in valid) / len(valid))
                level = fsum(levels)
                flip = objective["mu"] * weight if objective else 0.
                if objective:
                    costs = level * _paired_distortion(paired, rungs, distortion) + flip * distortion
                if planning and prices.available_mask[layer][e].any():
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


def _targets(losses, mask, plan, solve, topology, params):
    """The rank budget excludes fixed bytes. One slot costs the same for each routed expert."""
    need(topology in WORKSPACE, "sparse solve needs TP1 or TP2 with EP=1")
    reserve = WORKSPACE[topology] if layout.has_native(plan) else 0
    ranks = 1 if topology == "tp1" else 2
    cap = solve["admission_limit_bytes"] - reserve
    rungs = tuple(solve["tier_rungs"])
    step, _ = dp._tier_slots(rungs)
    n = len(losses)
    upper = cap * ranks * 2048 // params
    budgets = {t: (min(n * t, upper) - n * rungs[0]) // step for t in solve["target_rungs"]}
    need(min(budgets.values()) >= 0, "no sparse budget after MX workspace reserve")
    feasible = dp.pareto_rungs(losses, mask)
    need(feasible.any(1).all(), "expert has no admitted sparse rate")
    tables = dp.build_owner_tier_tables(losses, feasible, [0] * n, {0: max(budgets.values())},
                                        dp.TieredDPConfig(rungs, solve["min_rung_q256"]))
    for target, limit in budgets.items():
        curve = tables.curve(0, limit, limit)
        need(curve, f"no admitted solution under target R{target}")
        picks, loss = tables.backtrack({0: curve[0][0]})
        yield target, picks, dict(loss=str(loss), mx_workspace_bytes=reserve, payload_cap_bytes=cap,
                                  payload_bytes=ceil(Fraction(sum(picks) * params, 2048 * ranks)))


def _boundary(prices, plan, policy, losses, mask, codecs, exposure, targets):
    """Rank missing winners and their uncertain Pareto neighbors by loss at risk."""
    surface, scored = prices.surface, {}
    rungs = surface.tier_rungs
    mu = policy["solve"].get("flip_mu", 0.)
    pareto = dp.pareto_rungs(losses, mask)
    for _, picks, _ in targets:
        for row, q in enumerate(picks):
            layer, e = divmod(row, plan["experts"])
            live = list(np.flatnonzero(pareto[row]))
            pos = live.index(rungs.index(q))
            for i in live[max(0, pos - 1):pos + 2]:
                rate = rungs[i]
                if plan["cell_states"][str(layer)][e][i] != layout.MISSING or codecs[row][i] != URTQ:
                    continue
                variance = float(surface.var_log_s[layer][:, i].max())
                uncertainty = min(1., sqrt(variance)) if isfinite(variance) else 1.
                winner = rate == q
                if not winner and (not uncertainty or plan["waves"][0]["price_mode"] == select.PRICE_MODE_FROZEN_RANK1):
                    continue
                risk = losses[row, i] * uncertainty
                if winner:
                    prior = losses[row, :i][np.isfinite(prices.planned_b2[layer][e, :i])]
                    risk += max(0., prior.min() - losses[row, i]) if prior.size else losses[row, i]
                # The extra early-layer term only ranks acquisitions. It never changes the solve objective.
                if layer <= 6:
                    risk += mu * exposure[row] * dp.rate_distortion(layout.rate(rate))
                key = layer, e, rate
                scored[key] = max(scored.get(key, (False, 0.)), (winner, float(risk)))
    ordered = sorted(scored, key=lambda k: (not scored[k][0], -scored[k][1], k))
    rescue = {}
    for l, e, q in ordered:
        if scored[l, e, q][0] and not prices.available_mask[l][e].any():
            rescue.setdefault((l, e), (l, e, q))
    first = set(rescue.values())
    need(len(first) <= policy["max_pairs"], "too few pairs to cover experts without an admitted rate")
    requested = defaultdict(dict)
    for l, e, q in sorted(ordered, key=lambda k: k not in first)[:policy["max_pairs"]]:
        requested[l][e, q] = ("guard_fallback" if (l, e, q) in first else "winner" if scored[l, e, q][0] else "boundary")
    return requested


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


def sparse_frontier(doc, policy, topology, *, planning):
    """Acquisition can interpolate. Final prices require all three admitted projections."""
    solve = policy["solve"]
    price_cells = select.estimate_sparse_prices if planning else select.build_executable_sparse_prices
    prices = fit_sparse_pool(doc, price_cells, solve.get("routing_prior_beta", dp.DEFAULT_ROUTING_PRIOR_BETA))
    plan = doc["sparse_evidence"]["seal"]["plan"]
    losses, mask, codecs, exposure = _sparse_rate_menu(doc, prices, policy, planning)
    shapes = {tuple(next(iter(menu.values()))["shape"]) for leaf, menu in doc["per_unit"].items() if ".experts." in leaf}
    sizes = {n * k for n, k in shapes}
    need(len(sizes) == 1, "sparse tiers need equal routed projection sizes")
    targets = list(_targets(losses, mask, plan, solve, topology, 3 * sizes.pop()))
    arms = {}
    for target, picks, facts in targets:
        assignments = [[codecs[i][prices.surface.tier_rungs.index(q)], q] for i, q in enumerate(picks)]
        arms[f"tier-{target}"] = dict(facts, assignments=assignments)
    result = dict(schema="prismaquant.dsv41_sparse_selection.v1" if planning else "prismaquant.dsv41_sparse_solve.v1",
                  objective=dp.pooled_objective(solve), arms=arms, topology=topology, policy_sha256=codec.sha256(policy),
                  plan_sha256=doc["evidence"]["bound"]["plan_sha256"], costs_sha256=doc.verified_sha256)
    if planning:
        result["wave"] = _pack(plan, _boundary(prices, plan, policy, losses, mask, codecs, exposure, targets))
    return result


def derive_sparse_frontier(spec, decision):
    """Rebuild the selector or solve from the accepted receipts. No serialized prices authorize an option."""
    from . import pqx_b2_receipts as b2

    policy, receipts = spec["policy"], spec["receipts"]
    plan, plan_sha = load_dsv41_json(**spec["plan"])
    evidence = decision["evidence"]
    need(decision["policy_sha256"] == codec.sha256(policy), "decision belongs to another sparse policy")
    manifest, _ = load_dsv41_json(**spec["manifest"])
    release, release_sha = load_dsv41_json(**policy["solve"]["plan_inputs"])
    topology = release["release_topology"]
    need(decision["plans"].get(topology) == release_sha and all(release[k] == evidence[k]
         for k in ("config_sha256", "index_sha256", "roster_sha256")), "another sparse solve plan or roster")
    need(evidence["bound"]["plan_sha256"] == plan_sha and evidence["pool_manifest_sha256"] == spec["pool"]["sha256"]
         and Path(evidence["bound"]["pool"]) == Path(spec["pool"]["path"]).parent, "another sealed wave plan or pool")
    need(manifest["schema"] == "dsv41.b2_manifest.v2" and manifest["decision_sha256"] == spec["decision"]["sha256"]
         and manifest["receipts"] == {"b2_" + k: v["sha256"] for k, v in receipts.items()}, "another wave B2 manifest")
    targets = b2.draw_targets(Path(), spec["draw"], evidence)
    need(sum(targets) == manifest["active_targets"], "wave draw differs from sealed B2")
    doc = b2.pool_cost_document(release, release_sha, evidence["bound"]["pool"],
                                (load_dsv41_json(**receipts[k])[0] for k in sorted(receipts)), evidence, targets, workers=1)
    planning = spec["op"] == "select"
    result = sparse_frontier(doc, policy, topology, planning=planning)
    result.update(inputs={k: spec[k] for k in ("decision", "manifest", "receipts", "plan", "pool")},
                  solve_sha256=policy["solve_sha256"])
    if not planning:
        return {"solve": result}
    wave = result.pop("wave")
    expanded = layout.rebuild_sparse_plan(plan, [*plan["waves"], wave]) if wave["units"] else plan
    result.update(wave_sha256=layout.manifest_sha256(wave), expanded_plan_sha256=bytes_sha256hex(encode_dsv41_json(expanded)))
    return dict(selection=result, wave=wave, plan=expanded)
