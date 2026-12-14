"""Select one measured K=1 draft or target-only decode for each replayed PACT tier."""
from fractions import Fraction
from time import perf_counter_ns

from .commingling_receipt import admit_family_rungs
from .contract_checks import Contract, exact_json_equals
from .pact_campaign_roles import format_lane, tier_admits


SCHEMA = "prismaquant.pact_mtp_measurements.v1"
check = Contract(ValueError, "PACT MTP: ")


def time_steps_ns(step, *, synchronize, repeats, clock=perf_counter_ns):
    """Time warmed decode steps. Include device completion and host launch in each sample."""
    samples = []
    synchronize()
    for _ in range(check.integer(repeats, where="repeats", minimum=1)):
        start = clock()
        step()
        synchronize()
        samples.append(clock() - start)
    return samples


def _mean_ns(samples):
    check.require(isinstance(samples, list) and samples and all(type(t) is int and t > 0 for t in samples),
                  "expected positive integer step times in ns")
    return Fraction(sum(samples), len(samples))


def capture_pair(logits, *, assignment_sha256, wire_sha256, formats, body_resident_by_rank, resident_by_rank,
                 target_ns, draft_ns, verify_ns):
    """Reduce aligned logits on device. Supply body and total bytes from the enabled census."""
    import torch

    count = 0
    overlap = 0
    with torch.no_grad():
        for target, draft in logits:
            check.require(target.ndim == 2 and target.shape == draft.shape and target.numel()
                          and target.is_floating_point() and draft.is_floating_point(),
                          "expected matching [positions, vocabulary] logits")
            p = target.softmax(-1, dtype=torch.float64)
            q = draft.softmax(-1, dtype=torch.float64)
            overlap = overlap + torch.minimum(p, q).sum()
            count += target.size(0)
    check.require(count, "empty paired trace")
    mass = overlap.clamp_max(count).item()
    check.require(0 <= mass <= count, "invalid sampling distribution")
    row = dict(assignment_sha256=assignment_sha256, wire_sha256=wire_sha256, formats=formats,
               body_resident_by_rank=body_resident_by_rank, resident_by_rank=resident_by_rank,
               positions=count, overlap_sum=mass,
               target_ns=target_ns, draft_ns=draft_ns, verify_ns=verify_ns)
    _timing(row)
    return row


def _timing(row):
    count = check.integer(row["positions"], where="positions", minimum=1)
    mass = row["overlap_sum"]
    check.require(type(mass) in (float, int) and 0 <= mass <= count, "invalid overlap sum")
    draft, verify = map(_mean_ns, (row["draft_ns"], row["verify_ns"]))
    _mean_ns(row["target_ns"])
    check.require(len(row["target_ns"]) == len(row["draft_ns"]) == len(row["verify_ns"]),
                  "unpaired step times")
    alpha = Fraction(mass) / count
    return (draft + verify) / (1 + alpha), alpha


def _measured_options(bodies, replay, plan, tier):
    wires = {}
    positions = None
    for assignment, body in check.mapping(bodies, where="bodies").items():
        check.require(assignment in replay, "unreplayed body assignment")
        loss, case, point, resident = replay[assignment]
        check.exact_mapping(body, keys={"resident_by_rank", "target_ns", "pairs"}, where="body")
        check.require(exact_json_equals(body["resident_by_rank"], resident), "body census differs from replay")
        target = _mean_ns(body["target_ns"])
        base = dict(case=case, point_id=point, assignment_sha256=assignment, body_loss=str(loss),
                    body_resident_by_rank=resident)
        yield target, loss, base | dict(mtp=None, resident_by_rank=resident)
        seen = set()
        check.require(isinstance(body["pairs"], list), "expected a list of paired observations")
        for pair in body["pairs"]:
            check.exact_mapping(pair, keys={"assignment_sha256", "wire_sha256", "formats",
                                            "body_resident_by_rank", "resident_by_rank",
                                            "positions", "overlap_sum", "target_ns", "draft_ns", "verify_ns"}, where="pair")
            wire = check.sha256(pair["wire_sha256"], where="wire_sha256")
            formats = check.exact_mapping(pair["formats"], keys=plan["formats"], where="draft formats")
            check.require(wire not in seen and wires.setdefault(wire, formats) == formats,
                          "duplicate or inconsistent draft wire")
            seen.add(wire)
            for module, fmt in formats.items():
                check.require(isinstance(fmt, str) and tier_admits(tier, fmt), "excluded draft format")
                family, contract, rate = format_lane(fmt)
                kind = "routed_moe" if module in plan.get("stacks", {}) else "dense"
                admit_family_rungs(family, kind, contract, [rate])
            enabled = pair["resident_by_rank"]
            check.require(exact_json_equals(pair["body_resident_by_rank"], resident)
                          and isinstance(enabled, list) and len(enabled) == len(resident)
                          and all(type(n) is int and n > b for n, b in zip(enabled, resident)),
                          "invalid enabled census by rank")
            effective, alpha = _timing(pair)
            check.require(pair["assignment_sha256"] == assignment and pair["target_ns"] == body["target_ns"]
                          and positions in (None, pair["positions"]), "different body, control, or trace length")
            positions = pair["positions"]
            draft = dict(formats=formats, wire_sha256=wire, alpha=str(alpha),
                         resident_by_rank=[n - b for n, b in zip(enabled, resident)])
            yield effective, loss, base | dict(mtp=draft, resident_by_rank=enabled)


def select_mtp_tiers(measured, *, cases, assignments, mtp_plan, tier, prices_sha256, solved_sha256, gate_trace_sha256):
    """Minimize time per emitted token over the paired menu under each case's rank and body loss limits."""
    binding = dict(schema=SCHEMA, prices_sha256=prices_sha256, solved_sha256=solved_sha256,
                   gate_trace_sha256=gate_trace_sha256)
    check.exact_mapping(measured, keys={*binding, "tiers", "bodies"}, where="measurements")
    check.require(all(measured[k] == v for k, v in binding.items()), "measurement scope differs")
    check.require(mtp_plan and mtp_plan["formats"] and tier, "missing draft plan or platform tier")
    replay = {}
    for name, case in sorted(cases.items()):
        if not case["complete"]:
            continue
        for p in case["pareto_curve"]:
            point = p["point_id"]
            loss = Fraction(p["loss_ticks"], case["loss_scale"])
            row = loss, name, point, p["resident_by_rank"]
            prior = replay.setdefault(assignments[point], row)
            check.require(prior[0] == loss and prior[3] == row[3], "inconsistent replay for one assignment")
    options = list(_measured_options(measured["bodies"], replay, mtp_plan, tier))
    tiers = measured["tiers"]
    check.require(isinstance(tiers, list) and tiers and all(isinstance(t, str) and t in cases for t in tiers),
                  "missing or unknown resident tier")
    picks, budgets = {}, set()
    for name in tiers:
        case = cases[name]
        caps = case["caps"]
        cap = caps["resident"]
        check.require(case["complete"] and case["pareto_curve"] and cap and tuple(cap) not in budgets
                      and all(caps[k] is None for k in ("placement", "wire", "latency_ms"))
                      and "balanced_selection" not in case
                      and (case["objective"] == "decode_ms" or case["workload"].get("decode_only")),
                      "expected distinct resident-only decode tiers")
        budgets.add(tuple(cap))
        curve = case["pareto_curve"]
        ticks = min(p["loss_ticks"] for p in curve)
        best = Fraction(ticks, case["loss_scale"])
        controls = {assignments[p["point_id"]] for p in curve if p["loss_ticks"] == ticks}
        limit = best + abs(best) * Fraction(caps["max_loss_rel"] or 0)
        eligible = [(time, loss, row) for time, loss, row in options if loss <= limit
                    and all(n <= b for n, b in zip(row["resident_by_rank"], cap, strict=True))]
        check.require(any(row["assignment_sha256"] in controls and not row["mtp"] for _, _, row in eligible),
                      f"{name} lacks the full-budget target control")
        baseline = min(time for time, _, row in eligible if not row["mtp"])
        time, _, row = min(eligible, key=lambda x: (x[0], bool(x[2]["mtp"]), x[1], sum(x[2]["resident_by_rank"]),
                                                   x[2]["assignment_sha256"], (x[2]["mtp"] or {}).get("wire_sha256")))
        picks[name] = row | dict(cap_by_rank=cap, effective_ns=str(time), speedup=str(baseline / time))
    return picks
