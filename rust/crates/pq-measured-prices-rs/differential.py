"""Randomized differential parity: the Rust kernel against the Python reference.

    PRISMAQUANT_MEASURED_PRICES_RS=<binary> PRISMAQUANT_MEASURED_PRICES_RS_SHA256=<pin> \
        python differential.py [--seed N] [--bootstrap N] [--measurements N]

Three checks, each bit-exact on the cases the kernel answers:
  * bootstrap_sum: kernel percentiles equal the Python draw loop for random rows,
    draws, offsets, multiplicities and seeds (0, negative, above 2^32 and 2^64);
  * OperatorMeasurement: kernel acceptance implies Python acceptance with an equal
    median, Python refusal implies a kernel decline, and a kernel decline of a
    Python-accepted payload is allowed only for the declared conservative classes;
  * parse_measured_runtime_table: tables built with and without the kernel have
    one identity, and a corrupted resource time is refused under both.
Prints one JSON summary and exits nonzero on the first disagreement.
"""
import argparse
import copy
import json
import os
import random
import sys
from contextlib import contextmanager
from datetime import datetime, timezone

from prismaquant import measured_prices_rs as bridge
from prismaquant.measured_runtime_prices import (
    OperatorMeasurement, bootstrap_sum, parse_measured_runtime_table, parse_runtime_context)

sys.path.insert(0, os.path.dirname(__file__))
import bench  # noqa: E402

SHA = "a" * 64
counts = {}


def count(name):
    counts[name] = counts.get(name, 0) + 1


@contextmanager
def python_only():
    saved = {name: os.environ.pop(name) for name in (bridge.BINARY_ENV, bridge.PIN_ENV) if name in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def reference(fn, *args, **kwargs):
    with python_only():
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - parity includes the refusal
            return exc


def same(a, b):
    if isinstance(a, Exception) or isinstance(b, Exception):
        return type(a) is type(b) and str(a) == str(b)
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def check_bootstrap(rng):
    seeds = [0, -1, 237, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 2**63, 2**64 - 1, 2**64, -(2**64) - 3,
             rng.getrandbits(128), -rng.getrandbits(200)]
    scale = rng.choice((1e-300, 1e-6, 1.0, 1e6, 1e150))
    rows = [[rng.choice((1.0, 0.1, 3.0, 7.5)) * scale * rng.uniform(0.5, 2.0) for _ in range(rng.randint(1, 9))]
            for _ in range(rng.randint(1, 6))]
    draws = rng.choice((1, 2, 3, 7, 40, 199, 250))
    kwargs = dict(draws=draws, seed=rng.choice(seeds), offset_ms=rng.choice((0.0, 0.25, 3, -2.5)))
    if rng.random() < 0.4:
        kwargs["multiplicities"] = [rng.choice((1, 2, 5, 1000)) for _ in rows]
    expected = reference(bootstrap_sum, rows, **kwargs)
    engaged = []
    original = bridge._exchange
    bridge._exchange = lambda request: engaged.append(request["op"]) or original(request)
    try:
        actual = bootstrap_sum(rows, **kwargs)
    finally:
        bridge._exchange = original
    assert same(expected, actual), (rows, kwargs, expected, actual)
    count("bootstrap_cases")
    count("bootstrap_kernel_calls" if engaged else "bootstrap_python_only")


def mutate(rng, good):
    value = copy.deepcopy(good)
    for _ in range(rng.choice((0, 1, 1, 2))):
        field = rng.choice(list(good) + ["extra"])
        samples = value.get("samples_ms", [])
        choice = rng.randrange(14)
        if choice in (2, 3) and not (isinstance(samples, list) and samples):
            continue
        if choice == 0:
            value["method"] = rng.choice(("cuda_events", "gpu_profiler", "wall", "", 7, None))
        elif choice == 1:
            value["samples_ms"] = list(samples)[:rng.randint(0, 4)] if isinstance(samples, (list, tuple)) else []
        elif choice in (2, 3):
            samples[rng.randrange(len(samples))] = rng.choice(
                (0, 0.0, -0.0, -1.5, 5, 2**53, 2**53 + 1, 2**60, 10**400, True, False, None, "1.0", [1.0], 1e308, 5e-324))
        elif choice == 4:
            value["warmup_iterations"] = rng.choice((0, 1, 1.0, True, -3, 2**70, None, "3"))
        elif choice == 5:
            value["receipt_path"] = rng.choice(("", " ", "a b", " a", "a ", "a\n", "\x1ca", "a\x1f", "é", "a ",
                                               "a b", "\ud800x", "x" * 300, None, 5))
        elif choice == 6:
            value["receipt_sha256"] = rng.choice(("A" * 64, "a" * 63, "a" * 65, "g" * 64, "", "a" * 63 + "\n", None))
        elif choice == 7:
            value.pop(rng.choice(list(good)), None)
        elif choice == 8:
            value["extra"] = 1
        elif choice == 9:
            value[field if field != "extra" else "extra2"] = rng.choice((None, 1, [], {}))
        elif choice == 10 and isinstance(samples, list):
            value["samples_ms"] = tuple(samples)
        else:
            continue
    return value


def conservative(value, median):
    """Why a kernel decline of a Python-accepted payload is allowed, else None."""
    if median in (float("inf"), float("-inf")):
        return "median_overflow"
    text = value.get("receipt_path")
    if isinstance(text, str) and not text.isascii():
        return "non_ascii_text"
    if any(type(v) is int and v > 2**53 for v in value["samples_ms"]):
        return "integer_above_2_53"
    if type(value.get("warmup_iterations")) is int and value["warmup_iterations"] >= 2**64:
        return "warmup_above_u64"
    return None


def check_measurements(rng, total):
    good = {"method": "cuda_events", "samples_ms": [1.0, 2.0, 3.0], "warmup_iterations": 3,
            "receipt_path": "r.txt", "receipt_sha256": SHA}
    cases = []
    for _ in range(total):
        base = copy.deepcopy(good)
        base["samples_ms"] = [rng.choice((rng.uniform(0.001, 50.0), 1e-9 * rng.random(), float(rng.randint(1, 9))))
                              for _ in range(rng.randint(3, 8))]
        cases.append(mutate(rng, base))
    for code in range(128):  # every ASCII code point at both ends of a path
        for text in (f"a{chr(code)}", f"{chr(code)}a", f"a{chr(code)}a"):
            cases.append(dict(good, receipt_path=text))
    for code in range(128, 0x3200):  # a dense slice of non-ASCII text, which must decline
        cases.append(dict(good, receipt_path=f"a{chr(code)}"))
    answers = bridge.measurement_medians([json_safe(case) for case in cases])
    assert answers is not None, "the kernel is not configured"
    for case, answer in zip(cases, answers):
        try:
            expected = OperatorMeasurement.from_dict(case).median_ms
        except Exception:  # noqa: BLE001 - any refusal, including OverflowError
            expected = None
        if answer is not None:
            assert expected is not None and answer == expected and repr(answer) == repr(expected), (case, answer, expected)
            count("measurement_both_accept")
        elif expected is None:
            count("measurement_both_refuse")
        else:
            why = conservative(case, expected)
            assert why, ("kernel declined a payload outside the declared classes", case)
            count("measurement_decline_" + why)
    counts["measurement_cases"] = len(cases)


def json_safe(case):
    try:
        json.dumps(case, allow_nan=False)
        return case
    except (TypeError, ValueError):
        return None  # unencodable: the bridge never sends it, Python alone answers


def check_tables(rng, total):
    now = datetime(2026, 9, 5, tzinfo=timezone.utc)
    for index in range(total):
        payload = bench.synthetic(rng.randint(1, 6), rng.randint(3, 9))
        if index % 3 == 1:
            payload["rows"][rng.randrange(len(payload["rows"]))]["resources"]["prefill_ms"] += 0.5
        if index % 3 == 2:
            payload["rows"][rng.randrange(len(payload["rows"]))]["prefill"]["samples_ms"][0] = rng.choice((0, -1.0, 2**54))
        context = parse_runtime_context(payload["context"])
        call = lambda: parse_measured_runtime_table(payload, expected_context=context, expected_cost_sha256=SHA, now=now)
        expected, actual = reference(call), None
        try:
            actual = call()
        except Exception as exc:  # noqa: BLE001
            actual = exc
        if isinstance(expected, Exception) or isinstance(actual, Exception):
            assert same(expected, actual), (index, expected, actual)
            count("table_both_refuse")
        else:
            assert expected.identity() == actual.identity() and expected.rows == actual.rows, index
            count("table_identical")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--bootstrap", type=int, default=400)
    parser.add_argument("--measurements", type=int, default=30000)
    parser.add_argument("--tables", type=int, default=60)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    assert os.environ.get(bridge.BINARY_ENV) and os.environ.get(bridge.PIN_ENV), "configure the kernel"
    for _ in range(args.bootstrap):
        check_bootstrap(rng)
    check_measurements(rng, args.measurements)
    check_tables(rng, args.tables)
    assert counts.get("bootstrap_kernel_calls", 0) > args.bootstrap // 2, "the kernel answered too few draws"
    print(json.dumps({"seed": args.seed, "result": "parity", **dict(sorted(counts.items()))}, indent=1))


if __name__ == "__main__":
    main()
