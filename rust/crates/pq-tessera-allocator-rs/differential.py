"""Randomized differential: the Python reference against the Rust engine, outcome for outcome.

Usage: differential.py CASES SEED     (needs PQ_TESSERA_ALLOCATOR_RS to name the release binary)
Each case runs the frontier, the hull and the adaptive proposal twice, once with the engine off
and once with it on. An outcome is the canonical ``as_dict()`` bytes or the exception type and
text. Any difference exits 1, and so does an engine failure (it raises) or an op the engine
never served. "Accepted" counts answers that came back from the bridge, which returns one only
after Python has proved it; a declined or rejected answer is not counted. The line printed last
is the evidence: matched outcomes, accepted answers per op, and the dangerous direction, cases
where the reference refuses but the engine's answer was accepted.
"""
import json
import math
import os
import random
import sys
from collections import Counter
from dataclasses import replace
from types import MappingProxyType

from prismaquant import tessera_allocator as ta
from prismaquant.tessera_formats import get_tessera_family

FAMILY = "TESSERA_E4M3_K1"
ENGINE = os.environ["PQ_TESSERA_ALLOCATOR_RS"]
LO, HI = get_tessera_family(FAMILY).mathematical_q256_bounds
TEMPLATE = ta.build_tessera_allocator_candidate(
    "u", (256, 256), family=FAMILY, body_rate_q256=LO, layout="tight", schedule=None,
    alphabets=None, predicted_dloss=1.0, target_profile="research")
DENIED = replace(TEMPLATE.servability, capability_legal=False)
LOSSES = [0.0, -0.0, 5e-324, 1e-320, 2.2250738585072014e-308, 1e-300, 1e-10, 0.1, 0.3, 1.0, 1.5, 2.0,
          3.14159, 1e10, 1e300, 1.7976931348623157e308, 8.98846567431158e307]
accepted = Counter()
real_chosen, real_refine = ta._rust_chosen, ta._refine_rust


def counting_chosen(op, *args, **kwargs):
    result = real_chosen(op, *args, **kwargs)
    accepted[op] += result is not None
    return result


def counting_refine(*args, **kwargs):
    result = real_refine(*args, **kwargs)
    accepted["refine"] += result is not None
    return result


def record(rng, unit, q, nbytes, loss, stderr, legal, recipe):
    footprint = {**TEMPLATE.footprint, "total_bytes": nbytes, "body_rate_q256": q,
                 "pre_render_recipe_identity_sha256": recipe}
    stub = object.__new__(ta.TesseraAllocatorCandidate)
    for name, value in dict(
            unit_name=unit, family=TEMPLATE.family, body_rate_q256=q, layout="tight", variant_label=None,
            footprint=MappingProxyType(footprint), predicted_dloss_mean=loss, predicted_dloss_stderr=stderr,
            servability=TEMPLATE.servability if legal else DENIED, quality_provenance=None).items():
        object.__setattr__(stub, name, value)
    return stub


def case(rng):
    count = rng.choice([1, 1, 2, 3, 5, 8, 13, 30, 80])
    style = rng.choice(["strict", "strict", "mixed", "ties", "extreme"])
    qs = rng.sample(range(LO, HI + 1), min(count, HI - LO + 1))
    if style == "ties" and count > 2:
        qs[1] = qs[0]  # duplicate address: the reference refuses
    nbytes = sorted(rng.randrange(1, 1 << rng.choice([8, 20, 40, 62])) for _ in qs)
    if style in ("mixed", "ties"):
        nbytes = [rng.choice(nbytes) for _ in nbytes]
    pool = LOSSES if style == "extreme" else [rng.random() * 40 for _ in range(6)] + LOSSES[:12]
    decreasing = sorted((rng.choice(pool) for _ in qs), reverse=style == "strict")
    records = []
    for index, (q, size, loss) in enumerate(zip(qs, nbytes, decreasing)):
        stderr = None if rng.random() < 0.1 else rng.choice([0.0, 1e-3, loss * 0.02, 1e300])
        recipe = ("%064x" % (index if style != "ties" or index != 1 else 0)) if rng.random() < 0.97 else "%064x" % 7
        records.append(record(rng, "u", q, size, float(loss), stderr, rng.random() > 0.08, recipe))
    return records, rng.choice([0, 0, 1.96, 0.5, 3.0, 1e300]), rng.choice(
        [None, None, 0.0, 1e-300, 1e-5, 0.01, 1.0, 1e300, 1.7976931348623157e308]), rng.choice(
        [0, 1, 3, 10, 40, 1000]), rng.choice([2, 2, 3, 5, 50])


def outcome(call):
    try:
        return "ok", json.dumps(call().as_dict(), sort_keys=True)
    except BaseException as error:  # noqa: BLE001 - the exception itself is the compared outcome
        return "err", type(error).__name__, str(error)


def main():
    cases, seed = int(sys.argv[1]), int(sys.argv[2])
    rng = random.Random(seed)
    totals = Counter()
    for number in range(cases):
        records, z, alpha, points, gap = case(rng)
        calls = {
            "frontier": lambda: ta.tessera_pareto_frontier(records, uncertainty_z=z),
            "hull": lambda: ta.tessera_rate_distortion_hull(records, uncertainty_z=z),
            "adaptive": lambda: ta.adaptive_trellis_rate_surface(
                FAMILY, records, alpha_loss_per_byte=alpha, max_new_points=points,
                minimum_q256_gap=gap, uncertainty_z=z),
        }
        for name, call in calls.items():
            os.environ.pop("PQ_TESSERA_ALLOCATOR_RS", None)
            expected = outcome(call)
            os.environ["PQ_TESSERA_ALLOCATOR_RS"] = ENGINE
            ta._rust_chosen, ta._refine_rust = counting_chosen, counting_refine
            before = sum(accepted.values())
            actual = outcome(call)
            ta._rust_chosen, ta._refine_rust = real_chosen, real_refine
            answered = sum(accepted.values()) > before
            if expected != actual:
                print("MISMATCH", name, "case", number, "seed", seed, expected[:2], actual[:2], flush=True)
                sys.exit(1)
            totals[f"{name}.{expected[0]}"] += 1
            totals[f"{name}.engine_accepted"] += answered
            totals["outcomes"] += 1
            totals["both_refused_engine_accepted"] += expected[0] == "err" and answered
            if expected[0] == "err" and answered:
                totals["refusal:" + expected[1] + ":" + expected[2][:60]] += 1
    print(json.dumps({"seed": seed, "cases": cases, **dict(sorted(totals.items())),
                      **{f"accepted_{op}": accepted[op] for op in ("frontier", "hull", "refine")}}))
    if not all(accepted[op] for op in ("frontier", "hull", "refine")):
        print("an op was never served by the engine", flush=True)
        sys.exit(1)


main()
