"""Replay measured TP1 block choices under resident caps. No serving or promotion."""

import argparse
from collections import defaultdict
from fractions import Fraction
from math import fsum, inf, isfinite, lcm, nextafter
from pathlib import Path
import re

from scipy.optimize import milp

from prismaquant.activation_operators import weight_format
from prismaquant.contract_checks import strict_json_loads
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex, is_sha256hex
from prismaquant.exact_mckp import solve_exact_mckp
from prismaquant.pact_campaign_roles import block_format_key, format_lane
from prismaquant.pact_checkpoint_reuse import revision_reuse
from prismaquant.pact_continuous_surface import require_b2_measurement
from prismaquant.pact_frontier_acquisition import propose
from prismaquant.pact_release_master import ReleaseMaster
from prismaquant.pact_release_sharing import ReleaseBlock, ReleaseOption


def _masked_domain(schedule):
    """Keep prices behind a lookup. Uniform blocks reveal all their members together."""
    legal, sources, widths, owners = {}, {}, {}, set()
    for rows in schedule["blocks"]:
        if not rows:
            raise ValueError("empty block")
        name = rows[0]["operators"][0]["module"]
        members = sorted(rows[0]["assignment"])
        if not members or name in legal or owners.intersection(members):
            raise ValueError("empty or overlapping block")
        owners.update(members)
        layer = re.search(r"\.layers\.(\d+)\.", name)
        kind = "routed_moe" if name.endswith(".experts") else "head" if name == "lm_head" else "dense"
        choices = []
        legal[name] = dict(layer=int(layer[1]) if layer else -1, structure=kind, choices=choices)
        uniform = all(len(set(row["assignment"].values())) == 1 for row in rows)
        for row in rows:
            assignment = row["assignment"]
            size, = row["resident_bytes"]
            if sorted(assignment) != members or row["operators"][0]["module"] != name:
                raise ValueError(f"incomplete block {name}")
            if uniform:
                assignment = {name: next(iter(assignment.values()))}
            elif kind == "routed_moe":
                from prismaquant.pact_release_schedule import measured_class_count

                if measured_class_count(members, [assignment[u] for u in members]) != 1:
                    raise ValueError("replay requires one expert class")
            choices.append(dict(assignment=assignment, resident_bytes=size))
            for u, f in assignment.items():
                widths[u] = (kind, len(members) if uniform else 1)
                if uniform:
                    sources[u, f] = row

    def read(u, f):
        row = sources[u, f] if (u, f) in sources else schedule["per_unit"][u][f]
        require_b2_measurement(row)
        value = row["loss"] if (u, f) in sources else row["b2"]
        loss = Fraction(value)
        if isinstance(value, bool) or loss < 0:
            raise ValueError("invalid B2")
        return loss

    return legal, widths, read


def _wires(cells):
    return {(u, weight_format(f)) for u, f in cells}


def acquire(legal, read, caps, fixed, *, batch_size, max_rounds):
    """The planner sees the roster and resident sizes. Only reveal() reads B2."""
    # HiGHS fixes its process thread count on first use. Match ReleaseMaster before water_fill runs.
    init = milp([1.], options={"threads": 1})
    if not init.success:
        raise ValueError(f"cannot start single-thread HiGHS: {init.message}")
    lanes = defaultdict(set)
    for block in legal.values():
        for choice in block["choices"]:
            for u, f in choice["assignment"].items():
                lanes[u, *format_lane(f)[:2]].add(f)
    seeds = {(u, f) for (u, *_), fs in lanes.items()
             for f in ([f for f in fs if format_lane(f)[2] % 128 == 0] or [max(fs, key=format_lane)])}
    observations, seen, trace = defaultdict(dict), {}, []

    def reveal(cells):
        fresh = sorted(set(cells) - seen.keys())
        trace.append(fresh)
        for u, f in fresh:
            exact = seen[u, f] = read(u, f)
            # Round down for the public float lower bound. Recheck the exact upper bound below.
            y = float(exact)
            observations[u][f] = {"b2": nextafter(y, -inf) if y > exact else y}

    reveal(seeds)
    budgets = [dict(resident_bytes=c) for c in caps]
    while True:
        plan = propose(observations, legal, budgets, _wires(seen), fixed_bytes=fixed, max_dp_work=0)
        bounds = {}
        for cap, row in zip(caps, plan["releases"], strict=True):
            lower, selected = row["lower"], row["assignment"]
            upper = sum(seen[k] for k in selected.items()) if selected else None
            certified = upper is not None and (upper == 0 or upper * 200 < 201 * Fraction(lower))
            bounds[cap] = dict(lower=lower, certified=certified)
        batches = plan["next_batches"][:batch_size]
        if all(b["certified"] for b in bounds.values()) or len(trace) > max_rounds or not batches:
            return seen, trace, bounds
        reveal(k for batch in batches for k in batch["missing_evals"])


def _options(schedule, legal, read):
    menus, phases = {}, {}
    for (name, block), rows in zip(legal.items(), schedule["blocks"], strict=True):
        menu = menus[name] = []
        for choice, row in zip(block["choices"], rows, strict=True):
            assignment = choice["assignment"]
            fmt = block_format_key(assignment)
            rates = tuple(format_lane(assignment[u])[::2] for u in sorted(assignment))
            key = name, block_format_key({u: weight_format(f) for u, f in assignment.items()})
            loss = sum(read(u, f) for u, f in assignment.items())
            if type(row["wire_bytes"]) is not int or row["wire_bytes"] <= 0:
                raise ValueError(f"{name}: invalid wire bytes")
            if loss != Fraction(row["loss"]):
                raise ValueError(f"{name}: B2 differs from member sum")
            option = ReleaseOption(fmt, rates, (key,), tuple(row["resident_bytes"]), loss)
            menu.append((option, assignment, row["wire_bytes"]))
            phases[name, fmt] = {p: Fraction(t) for p, t in row.get("phase_ms", {}).items()}
    return menus, phases


def _winners(menus, phases, caps, fixed, cells):
    available = {n: [r for r, a, _ in rows if all(k in cells for k in a.items())] for n, rows in menus.items()}
    if not all(available.values()):
        return {}
    scale = lcm(*(r.loss.denominator for options in available.values() for r in options))
    units = {n: [(r.fmt, int(r.loss * scale), r.resident[0]) for r in rows] for n, rows in available.items()}
    lookup = {(n, r.fmt): r for n, rows in available.items() for r in rows}
    result = {}
    for cap in caps:
        formats = solve_exact_mckp(units, max_bytes=cap - fixed)
        if formats is None:
            continue
        rows = [lookup[k] for k in formats.items()]
        loss = sum(r.loss for r in rows)
        times = [phases[k] for k in formats.items()]
        result[cap] = dict(b2=float(loss), b2_exact=str(loss), formats=formats,
                           resident_bytes=fixed + sum(r.resident[0] for r in rows),
                           isolated_ms={p: float(sum(t[p] for t in times)) for p in set.intersection(*map(set, times))})
    return result


def _master(menus, caps, fixed, pin):
    blocks, payload = {}, {}
    for name, rows in menus.items():
        for option, _, size in rows:
            key, = option.keys
            if payload.setdefault(key, size) != size:
                raise ValueError("activation aliases disagree on frame bytes")
        ladder = [tuple(r for r, _, _ in rows)] * len(caps)
        if pin:
            ladder[-1] = tuple(r for r in ladder[-1] if r.fmt == pin[name])
        blocks[name] = ReleaseBlock(tuple(ladder))
    return ReleaseMaster(blocks, payload, caps, [fixed] * len(caps))


def _sharing(menus, caps, fixed, winners, files):
    results = {}
    for mode, pin in (("unpinned", None), ("pinned", winners[caps[-1]]["formats"])):
        report = _master(menus, caps, fixed, pin).solve()
        ref = report.pop("independent")
        if any(r["formats"] != winners[c]["formats"] for c, r in zip(caps, ref["releases"], strict=True)):
            raise ValueError("sharing changed the independent reference")
        results["independent"] = ref
        report["saved_bytes"] = ref["unique_frame_bytes"] - report["unique_frame_bytes"]
        results[mode] = report
    for result in results.values():
        result["adjacent_new_file_bytes"] = None
        if files is not None:
            revisions = {}
            for cap, r in zip(caps, result["releases"], strict=True):
                revision = revisions[str(cap)] = {}
                for n, f in r["formats"].items():
                    record = files[n][f]
                    if not is_sha256hex(record["sha256"]) or type(record["bytes"]) is not int or record["bytes"] <= 0:
                        raise ValueError("invalid packaged file")
                    revision[n + ".safetensors"] = record
            reuse = revision_reuse(revisions, {}, {"caps": list(revisions)})["release_ladders"]["caps"]
            result["adjacent_new_file_bytes"] = reuse["adjacent_new_file_bytes"]
    return results


def _work(arms, widths, rounds, timings):
    def cost(x):
        if type(x) not in (int, float) or not isfinite(x) or x < 0:
            raise ValueError("invalid timing")
        return x

    def total(keys):
        return sum(widths[u][1] for u, _ in keys)

    def seconds(keys, field):
        return fsum(widths[u][1] * cost(timings[widths[u][0]][f][field]) for u, f in sorted(keys))

    work = {}
    for arm, cells in arms.items():
        wires = _wires(cells)
        counts = work[arm] = dict(wires=total(wires), probes=total(cells))
        counts["unit_seconds"] = counts["wires"] + counts["probes"]
        if timings is not None:
            counts["encode_seconds"] = seconds(wires, "encode_seconds")
            counts["score_seconds"] = seconds(cells, "score_seconds")
            counts["teacher_seconds"] = cost(timings.get("teacher_seconds", 0)) * (rounds + 1 if arm == "D" else 1)
            counts["modeled_seconds"] = sum(counts[k] for k in ("encode_seconds", "score_seconds", "teacher_seconds"))
    for k, full in work["C"].items():
        saved = full - work["D"][k]
        work["D"][k + "_saved"] = saved
        if k in ("wires", "probes"):
            work["D"][k + "_avoided"] = saved / full
    return work


def masked_replay(schedule, caps, *, batch_size=32, max_rounds=64, share_caps=None, timings=None):
    fixed, = schedule["fixed_resident"]
    if (not caps or caps != sorted(set(caps)) or any(type(c) is not int or c < 0 for c in caps)
            or type(fixed) is not int or fixed < 0 or batch_size < 1 or max_rounds < 0):
        raise ValueError("invalid caps or acquisition budget")
    legal, widths, read = _masked_domain(schedule)
    floor = fixed + sum(min(c["resident_bytes"] for c in b["choices"]) for b in legal.values())
    feasible = [c for c in caps if c >= floor]
    if not feasible:
        raise ValueError("no feasible full-menu cap")
    seen, trace, bounds = acquire(legal, read, feasible, fixed, batch_size=batch_size, max_rounds=max_rounds)
    # Only now open the full table. Re-solve all three menus with the same independent integer solver.
    menus, phases = _options(schedule, legal, read)
    all_cells = {k for rows in menus.values() for _, a, _ in rows for k in a.items()}
    arms = dict(B=set(trace[0]), C=all_cells, D=seen.keys())
    winners = {a: _winners(menus, phases, feasible, fixed, cells) for a, cells in arms.items()}
    releases = []
    for cap in caps:
        b, c, d = (winners[a].get(cap) for a in "BCD")
        row = dict(cap=cap, B=b, C=c, D=d, unlocked=c is not None and b is None, **bounds.get(cap, {}))
        releases.append(row)
        if c:
            best = Fraction(c["b2_exact"])
            for key, choice in (("gain", b), ("regret", d)):
                if choice:
                    x = Fraction(choice["b2_exact"])
                    if x < best:
                        raise ValueError("a subset beats the full-menu reference")
                    denom = x if key == "gain" else best
                    delta = (x - best) / denom if denom else 0 if x == best else None
                    row[key] = float(delta) if delta is not None else None
                    row[key + "_exact"] = str(delta) if delta is not None else None
                    if key == "regret" and row["certified"] and (delta is None or delta >= Fraction(1, 200)):
                        raise ValueError("acquisition certificate contradicts exact regret")
            if d:
                row["match"] = d["formats"] == c["formats"]
                row["block_match"] = sum(d["formats"][n] == f for n, f in c["formats"].items()) / len(legal)
                if seen.keys() == all_cells:
                    row.update(certified=True, exact_lower=c["b2_exact"])
    share = feasible if share_caps is None else share_caps
    if share != sorted(set(share)) or not set(share) <= set(feasible):
        raise ValueError("sharing requires increasing feasible caps")
    rounds = len(trace) - 1
    matches = sum(r.get("match", False) for r in releases)
    return dict(schema="prismaquant.pact_masked_replay.v1", scope=schedule["scope_digest"], floor=floor,
                blocks=len(legal), choices=sum(map(len, menus.values())), releases=releases, rounds=rounds,
                exact_matches=matches, feasible_caps=len(feasible), match_rate=matches / len(feasible),
                batch_size=batch_size, max_rounds=max_rounds, reveals=trace,
                work=_work(arms, widths, rounds, timings), share_caps=share,
                sharing=_sharing(menus, share, fixed, winners["C"], schedule.get("packaged_files"))
                if len(share) > 1 else {})


def markdown(report):
    def value(x):
        return "—" if x is None else f"{x:.8g}"

    def pct(x):
        return "—" if x is None else f"{x:.4%}"

    lines = ["| Cap (B) | B B2 | C B2 | D B2 | Gain | Regret | Exact match | Blocks | Certified |",
             "|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for r in report["releases"]:
        losses = [value(r[a]["b2"] if r[a] else None) for a in "BCD"]
        gain = "unlocked" if r["unlocked"] else pct(r.get("gain"))
        lines.append("| " + " | ".join([str(r["cap"]), *losses, gain, pct(r.get("regret")),
                     str(r.get("match", "—")), pct(r.get("block_match")), str(r.get("certified", "—"))]) + " |")
    d = report["work"]["D"]
    lines += ["", f"D matches C at {report['exact_matches']} of {report['feasible_caps']} feasible caps "
              f"after {report['rounds']} acquisition round{'s' if report['rounds'] != 1 else ''}.",
              f"D avoids {pct(d['wires_avoided'])} of wires and {pct(d['probes_avoided'])} of probes.",
              f"The unit cost model saves {d['unit_seconds_saved']} s."]
    if "modeled_seconds_saved" in d:
        lines.append(f"The timing model saves {d['modeled_seconds_saved']:.2f} s.")
    if report["sharing"]:
        lines += ["", f"Sharing caps in bytes {report['share_caps']}", "",
                  "| E | Unique frame B | Saved B | Adjacent new frame B | New file B | B2 regret | Status |",
                  "|---|---:|---:|---|---|---|---|"]
        for mode, arm in report["sharing"].items():
            regret = ", ".join(pct(r["relative_b2_delta"]) for r in arm["releases"])
            lines.append(f"| {mode} | {arm['unique_frame_bytes']} | {arm.get('saved_bytes', 0)} | "
                         f"{arm['adjacent_new_wire_bytes']} | {arm['adjacent_new_file_bytes'] or '—'} | "
                         f"{regret} | {arm.get('status', 'reference')} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--caps", nargs="+", required=True, type=int, help="Increasing decimal byte limits")
    parser.add_argument("--share-caps", nargs="*", type=int, help="Subset for E. Pin the last independent winner.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-rounds", type=int, default=64)
    parser.add_argument("--timings", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args(argv)
    raw = args.schedule.read_bytes()
    timings = strict_json_loads(args.timings.read_bytes(), duplicate=ValueError) if args.timings else None
    result = masked_replay(strict_json_loads(raw, duplicate=ValueError), args.caps, batch_size=args.batch_size,
                           max_rounds=args.max_rounds, share_caps=args.share_caps, timings=timings)
    result.update(schedule_sha256=bytes_sha256hex(raw), timings=timings)
    args.json.write_text(DIRECT_ASCII_STRICT.text(result) + "\n")
    args.markdown.write_text(markdown(result))


if __name__ == "__main__":
    main()
