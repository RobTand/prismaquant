"""Randomized differential parity: the Rust kernel against the Python bootstrap_sum loop.

    PRISMAQUANT_MEASURED_PRICES_RS=<binary> PRISMAQUANT_MEASURED_PRICES_RS_SHA256=<pin> \
        python differential.py [--seed N] [--cases N]

Each case draws random rows (1-6 rows of 1-9 floats from 1e-300 to 1e150), draws (1 to
10000, the production default among them), an offset (float or int, negative too),
optional multiplicities, and a seed from 0, negatives, and values above 2^32 and 2^64.
The kernel result must equal the reference result bit for bit, and the kernel must have
replied status ok (a decline fails the case). A second block feeds inputs outside the exact subset
(ints, NaN, inf, empty rows, huge offsets and multiplicities) and requires the reference answer unchanged.
Prints one JSON summary and exits nonzero on the first disagreement.
"""
import argparse
import json
import os
import random
from contextlib import contextmanager

from prismaquant import measured_prices_rs as bridge
from prismaquant.measured_runtime_prices import bootstrap_sum

counts = {}


@contextmanager
def python_only():
    saved = {name: os.environ.pop(name) for name in (bridge.BINARY_ENV, bridge.PIN_ENV) if name in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def outcome(rows, kwargs):
    try:
        return json.dumps(bootstrap_sum(rows, **kwargs), sort_keys=True)
    except Exception as exc:  # noqa: BLE001 - parity includes the refusal
        return f"{type(exc).__name__}: {exc}"


def compare(rows, kwargs, name):
    """Run both engines; return how many kernel replies had status "ok" (declines do not count)."""
    with python_only():
        expected = outcome(rows, kwargs)
    statuses = []
    original = bridge._exchange

    def counting(memfd, request):
        reply = original(memfd, request)
        statuses.append(reply["status"] if reply else None)
        return reply

    bridge._exchange = counting
    try:
        actual = outcome(rows, kwargs)
    finally:
        bridge._exchange = original
    if expected != actual:
        raise RuntimeError(f"kernel and reference disagree: {(rows, kwargs, expected, actual)}")
    counts[name] = counts.get(name, 0) + 1
    return statuses.count("ok")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--cases", type=int, default=3000)
    args = parser.parse_args()
    if not (os.environ.get(bridge.BINARY_ENV) and os.environ.get(bridge.PIN_ENV)):
        raise RuntimeError("configure the kernel")
    if args.cases < 1:
        raise RuntimeError("--cases must be at least 1")
    rng = random.Random(args.seed)
    seeds = [0, -1, 237, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 2**63, 2**64 - 1, 2**64, -(2**64) - 3,
             rng.getrandbits(128), -rng.getrandbits(200)]
    for index in range(args.cases):
        scale = rng.choice((1e-300, 1e-6, 1.0, 1e6, 1e150))
        rows = [[rng.choice((1.0, 0.1, 3.0, 7.5)) * scale * rng.uniform(0.5, 2.0) for _ in range(rng.randint(1, 9))]
                for _ in range(rng.randint(1, 6))]
        kwargs = dict(draws=10000 if index % 500 == 0 else rng.choice((1, 2, 3, 7, 40, 199, 250)),
                      seed=rng.choice(seeds), offset_ms=rng.choice((0.0, 0.25, 3, -2.5)))
        if rng.random() < 0.4:
            kwargs["multiplicities"] = [rng.choice((1, 2, 5, 1000)) for _ in rows]
        if compare(rows, kwargs, "kernel_cases") != 1:
            raise RuntimeError(f"the kernel did not answer an in-subset case: {(rows, kwargs)}")
    outside = [([[1, 2, 3]], {}), ([[]], {}), ([[float("nan")]], {}), ([], {}), ([[1.0, 2.0]], {"offset_ms": 2**60}),
               ([[float("inf"), 1.0]], {}), ([[1e308, 1e308]], {"multiplicities": [2**60]})]
    for rows, extra in outside:
        compare(rows, dict(draws=20, seed=1, **extra), "outside_subset_cases")
    if counts.get("kernel_cases") != args.cases:
        raise RuntimeError(f"verified {counts.get('kernel_cases')} kernel cases, not {args.cases}")
    print(json.dumps({"seed": args.seed, "result": "parity", **dict(sorted(counts.items()))}, indent=1))


if __name__ == "__main__":
    main()
