"""PACT allocation of prefill activation formats for URTQ1 linears.

The trellis bytes of a URTQ1 leaf are the same in every activation format, so a format changes the loss and the prefill time but no wire
or resident byte. One serving unit is a stacked module (qkv, o, gate/up, down). Its options are TUPLES, one format per leaf, at the
measured latency of the tuple: siblings with unlike formats need more activation passes and launches, and that cost is in the
measurement. No format switch is free here and none is modelled. A tuple without a measurement is not an option.

Leaf costs add. A solver that minimizes noisy costs picks the leaves whose cost is too low by chance, so it needs shrunk estimates and not
probe values: ``fit_leaf_costs`` gets them from the measured loss of whole allocations. Times are integer ns in every sum and comparison.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import stat
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path

import numpy as np

try:
    from scipy.optimize import nnls
except ImportError:
    nnls = None

from .allocator_solver import Candidate, solve_runtime_frontier
from .digests import DIRECT_ASCII_LAX, bytes_sha256hex
from .exact_mckp import exact_integer_costs, solve_exact_mckp
from .pqx_checkpoint import (
    checkpoint_entries, fsync_dir, fsync_file, read_checkpoint_headers, read_checkpoint_sums, refresh_checkpoint_sums,
)
from .pqx_checkpoint_stage import staged_checkpoint
from .pqx_spec import (
    compact_leaf_storage,
    compress_pqx_sidecar,
    expand_leaf_storage,
    find_pqx_sidecar,
    read_pqx_sidecar,
)
from .measured_runtime_prices import RuntimeResources
from . import pqx_runtime
from .urtq_spec import URTQ1_ACTIVATION_TOKEN, is_urtq1_a16_only_leaf, tensor_owner

A16 = "bf16"
TOKEN = URTQ1_ACTIVATION_TOKEN
_RETIRED_TOKENS = frozenset({"per_leaf_activation_precision", TOKEN})
ACTIVATION_FORMATS = (A16, "fp8_e4m3", "int8", "nvfp4", "iu4")

Groups = Mapping[str, Sequence[str]]
LeafCosts = Mapping[str, Mapping[str, float]]
Latencies = Mapping[str, Mapping[tuple[str, ...], int]]


def fit_leaf_costs(probes: LeafCosts, measured: Sequence[tuple[str, Mapping[str, str], float, float]]) -> tuple[dict[str, dict[str, float]], dict]:
    """Leaf costs from measured allocations: ({leaf: {format: cost}}, report).

    Each row gives (run, {leaf: format}, loss above A16, standard error). Fit one scale per format by weighted least squares
    with machine epsilon as the lower bound. For scaled probes m, use ridge regression with prior variance spread² × mean(m) × m.
    Leaves with identical measurement columns get the same relative correction. Zero probes stay zero. Omit unmeasured formats.

    Let q be the effective degrees of freedom of the ridge fit per positive probe. Project the costs onto [m × floor^q, m / floor^q].
    A bank that resolves few directions can change the probe ratios only slightly. Duplicate rows cannot add independent directions.

    Choose spread and floor by the mean squared standardized error on held-out runs. The pair (0, 0) uses only scaled probes.
    Each fold fits scales and sets the minimum standard error to half the median on the other runs. Runs can share documents.
    """
    formats = sorted({f for _, modes, _, _ in measured for f in modes.values()} - {A16})
    leaves, runs = sorted(probes), np.array([row[0] for row in measured])
    if not formats or not set(formats) <= set(ACTIVATION_FORMATS) or not {leaf for _, modes, _, _ in measured for leaf in modes} <= set(leaves):
        raise ValueError(f"measured allocations must name probed leaves, formats of {ACTIVATION_FORMATS}, and one low-bit format or more")
    if len(set(runs)) < 2:
        raise ValueError("measured allocations of two runs or more are needed: the prior width is chosen on a held-out run")
    probe = np.array([[probes[leaf][f] for f in formats] for leaf in leaves], dtype=float)
    y, err = (np.array([row[i] for row in measured], dtype=float) for i in (2, 3))
    if not (np.isfinite(probe).all() and (probe >= 0).all() and np.isfinite(y).all() and np.isfinite(err).all() and (err > 0).all()):
        raise ValueError("probe costs must be finite and >= 0, losses finite, and standard errors positive")
    column = {(leaf, f): i * len(formats) + k for i, leaf in enumerate(leaves) for k, f in enumerate(formats)}
    x = np.zeros((len(y), len(column)))
    for i, (_, modes, _, _) in enumerate(measured):
        x[i, [column[item] for item in modes.items() if item[1] != A16]] = 1.0

    per_format = np.stack([x[:, k::len(formats)] @ probe[:, k] for k in range(len(formats))], 1)
    support = np.nextafter(0.0, probe.ravel())  # Smallest representable cost on each positive probe.

    def fit(rows):
        se = np.maximum(err, np.median(err[rows]) / 2)
        design, target = per_format[rows] / se[rows, None], y[rows] / se[rows]
        minimum = np.finfo(float).eps
        rhs = target - minimum * design.sum(axis=1)
        if nnls is None:
            # A unique nonnegative least-squares solution also solves the constrained problem.
            raw_scale, _, rank, _ = np.linalg.lstsq(design, rhs, rcond=None)
            if rank != len(formats) or (raw_scale < 0).any():
                raise ImportError("SciPy is required for constrained or rank-deficient activation cost fits")
        else:
            raw_scale = nnls(design, rhs)[0]
        scale = minimum + raw_scale
        mean = np.maximum((probe * scale).ravel(), support)
        width = np.sqrt(mean) * np.sqrt(mean.mean())
        a = x[rows] / se[rows, None]
        # Use one SVD for all ridge penalties. The trace of the smoother counts independent directions.
        u, s, vt = np.linalg.svd(a * width, full_matrices=False)
        residual = u.T @ (target - a @ mean)
        estimates = {(0.0, 0.0): mean}
        for spread in (0.25, 0.5, 1.0, 2.0, 4.0):
            gain = s / (s**2 + spread**-2)
            estimate = mean + width * (vt.T @ (gain * residual))
            share = (s @ gain) / max(1, np.count_nonzero(mean))
            for floor in (0.5, 0.25, 0.125):
                limit = floor**-share
                estimates[spread, floor] = np.clip(estimate, np.maximum(mean / limit, support), mean * limit)
        return estimates, se

    error = {}
    for run in sorted(set(runs)):
        test = runs == run
        estimates, se = fit(~test)
        for h, cost in estimates.items():
            error[h] = error.get(h, 0.0) + float(np.sum(((x[test] @ cost - y[test]) / se[test]) ** 2)) / len(y)
    best = min(error, key=error.get)
    cost = fit(np.ones(len(y), bool))[0][best].reshape(probe.shape)
    report = {"spread": best[0], "floor": best[1], "held_out_error": error[best], "held_out_error_of_scaled_probes": error[0.0, 0.0]}
    return {leaf: {A16: 0.0, **dict(zip(formats, map(float, row)))} for leaf, row in zip(leaves, cost)}, report


def _check_owners(groups: Groups) -> None:
    owners = [leaf for leaves in groups.values() for leaf in leaves]
    if len(set(owners)) != len(owners) or not all(groups.values()):
        raise ValueError("every group needs leaves, and a leaf belongs to one group")


def group_options(groups: Groups, costs: LeafCosts, latency_ns: Latencies, formats: Sequence[str]) -> dict[str, dict[tuple[str, ...], tuple[float, int]]]:
    """{group: {format tuple: (loss, ns)}} of the measured tuples whose formats are all in ``formats``."""
    unknown = set(formats) - set(ACTIVATION_FORMATS)
    if unknown or A16 not in formats:
        raise ValueError(f"formats must contain {A16!r} and only {ACTIVATION_FORMATS}; got {tuple(formats)}")
    _check_owners(groups)
    out = {}
    for group, leaves in groups.items():
        table = {}
        for tup, ns in latency_ns[group].items():
            if len(tup) != len(leaves) or not set(tup) <= set(ACTIVATION_FORMATS):
                raise ValueError(f"{group}: {tup!r} is not one known format per leaf")
            if isinstance(ns, bool) or not isinstance(ns, int) or ns <= 0:
                raise ValueError(f"{group}@{tup}: the latency must be a positive integer of ns")
            if set(tup) <= set(formats):
                for leaf, fmt in zip(leaves, tup):
                    if fmt != A16 and is_urtq1_a16_only_leaf(leaf):
                        raise ValueError(f"{group}@{tup}: {leaf} requires A16 activations")
                loss = [0.0 if fmt == A16 else costs[leaf][fmt] for leaf, fmt in zip(leaves, tup)]
                if not all(math.isfinite(c) and c >= 0 for c in loss):
                    raise ValueError(f"{group}@{tup}: a leaf cost is negative or not finite")
                table[tup] = (math.fsum(loss), ns)
        if (A16,) * len(leaves) not in table:
            raise ValueError(f"{group}: the all-{A16} tuple has no measured latency")
        out[group] = table
    return out


def allocate(groups: Groups, costs: LeafCosts, latency_ns: Latencies, formats: Sequence[str], *, max_prefill_ns: int) -> dict[str, str] | None:
    """The minimum-loss {leaf: format} whose measured latency is at most ``max_prefill_ns``; None when no assignment fits."""
    options = group_options(groups, costs, latency_ns, formats)
    scaled, _ = exact_integer_costs({(g, t): loss for g, table in options.items() for t, (loss, _) in table.items()})
    pick = solve_exact_mckp({g: [("/".join(t), scaled[g, t], ns) for t, (_, ns) in table.items()] for g, table in options.items()},
                            max_bytes=max_prefill_ns)
    return None if pick is None else {leaf: fmt for g, key in pick.items() for leaf, fmt in zip(groups[g], key.split("/"))}


def allocate_joint(groups: Groups, rates: Mapping[str, Mapping[str, tuple[float, int]]], costs: Mapping[str, LeafCosts],
                   latency_ns: Mapping[str, Latencies], formats: Sequence[str], *, max_memory_bytes: int, max_prefill_ns: int,
                   max_states: int = 100_000) -> tuple[dict[str, str], dict[str, str]] | None:
    """Weight rate and activation formats together under a byte budget and a prefill budget: ({group: rate}, {leaf: format}).

    ``rates[group][rate]`` is (weight loss, bytes) of the encoded weights, ``costs[rate]`` and ``latency_ns[rate]`` are the activation
    inputs at that rate. The bytes of an option come from the rate alone. A search past ``max_states`` raises; it never returns a
    partial answer. ``solve_runtime_frontier`` only adds and compares its times, so it gets integer ns, which float64 adds exactly.
    """
    _check_owners(groups)
    candidates, resources, chosen = {g: [] for g in groups}, {}, {}
    for rate in sorted({r for table in rates.values() for r in table}):
        here = {g: leaves for g, leaves in groups.items() if rate in rates[g]}
        for g, table in group_options(here, costs[rate], latency_ns[rate], formats).items():
            weight_loss, size = rates[g][rate]
            for tup, (loss, ns) in table.items():
                name = f"{len(chosen):08d}"
                chosen[name] = rate, tup, size, ns
                candidates[g].append(Candidate(fmt=name, bits_per_param=0.0, memory_bytes=size, predicted_dloss=weight_loss + loss))
                resources[g, name] = RuntimeResources(prefill_ms=float(ns), decode_ms=None, serialized_bytes=size, resident_bytes=0,
                                                      peak_scratch_bytes=0, activation_bytes=0)
    frontier = solve_runtime_frontier(candidates, resources, max_memory_bytes=max_memory_bytes, max_prefill_ms=float(max_prefill_ns), max_states=max_states)
    if not frontier:
        return None
    best = min(frontier, key=lambda a: a.predicted_dloss)
    pick = {g: chosen[name] for g, name in dict(best.assignment).items()}
    if sum(p[2] for p in pick.values()) > max_memory_bytes or sum(p[3] for p in pick.values()) > max_prefill_ns:
        raise RuntimeError("the runtime frontier returned an assignment over a budget")
    return {g: p[0] for g, p in pick.items()}, {leaf: fmt for g, p in pick.items() for leaf, fmt in zip(groups[g], p[1])}


def declare(tensor_storage: dict, must_understand: Sequence[str], modes: Mapping[str, str]) -> list[str]:
    """Write ``modes`` into the pqx-1.0 leaf entries, in place, and return the new ``must_understand``.

    ``modes`` names every URTQ1 leaf of the checkpoint and nothing else. An older declaration of a leaf is removed. A16 stays undeclared.
    """
    urtq1 = {leaf for leaf, entry in tensor_storage.items() if entry.get("quant_format") == "urtq1"}
    if urtq1 != set(modes):
        raise ValueError(f"the assignment must name every URTQ1 leaf: missing {sorted(urtq1 - set(modes))[:3]}, not URTQ1 {sorted(set(modes) - urtq1)[:3]}")
    if not set(modes.values()) <= set(ACTIVATION_FORMATS):
        raise ValueError(f"unknown activation format in {sorted(set(modes.values()))}")
    bad_a16 = sorted(leaf for leaf, fmt in modes.items() if fmt != A16 and is_urtq1_a16_only_leaf(leaf))
    if bad_a16:
        raise ValueError(f"output heads, routed experts and grouped projections require A16 activations, got low-bit modes for {bad_a16[:3]}")
    for leaf, fmt in modes.items():
        for field in ("activation_bits", "activation_format"):
            tensor_storage[leaf].pop(field, None)
        if fmt != A16:
            tensor_storage[leaf]["activation_format"] = fmt
    low = any(e.get("activation_bits", 16) < 16 or e.get("activation_format") not in (None, A16, "fp16") for e in tensor_storage.values())
    return sorted({*must_understand} - _RETIRED_TOKENS | ({TOKEN} if low else set()))


def _sidecar_compression_of(name: str) -> str:
    if name.endswith(".zst"):
        return "zstd"
    if name.endswith(".gz"):
        return "gzip"
    return "none"


def write_checkpoint(base: Path, out: Path, modes: Mapping[str, str], *, verify_runtime: bool | None = None) -> None:
    """Write ``base`` with declared activation formats, supporting expanded, compact, and compressed sidecars.

    When ``vllm_pqx`` is installed (or ``verify_runtime=True``) and any low-bit activation format is declared,
    verifies the pinned ``vllm-pqx`` v2 activation capability first so older readers fail closed.
    """
    if os.path.lexists(out):
        raise FileExistsError(out)
    if out.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"{out} is inside the input checkpoint")
    entries = checkpoint_entries(base)
    if "SHA256SUMS" in entries:
        read_checkpoint_sums(base / "SHA256SUMS")
    has_low = any(fmt != A16 for fmt in modes.values())
    should_verify = has_low and (verify_runtime is True or (verify_runtime is None and importlib.util.find_spec("vllm_pqx") is not None))
    if should_verify:
        pqx_runtime.require_activation_precision_contract()
    sidecar_name = find_pqx_sidecar(base).name
    side = read_pqx_sidecar(base)
    config = json.loads((base / "config.json").read_text())
    was_compact = "tensor_storage" not in side
    if was_compact:
        shards, _, _, _ = read_checkpoint_headers(base)
        owners = sorted({tensor_owner(key)[0] for shard in shards.values() for key in shard["tensors"]})
        storage = expand_leaf_storage(side.get("leaf_defaults", {}), side.get("leaf_overrides", {}), owners)
    else:
        storage = side["tensor_storage"]
    understand = declare(storage, side.get("must_understand", ()), modes)
    if was_compact:
        side.update(compact_leaf_storage(storage))
    side["must_understand"] = config["quantization_config"]["must_understand"] = understand
    compression = _sidecar_compression_of(sidecar_name)
    side_json = DIRECT_ASCII_LAX.encoded(side)
    side_bytes = side_json + b"\n" if compression == "none" else compress_pqx_sidecar(side_json, compression)
    metadata = {sidecar_name: side_bytes, "config.json": (json.dumps(config, indent=2) + "\n").encode()}
    with staged_checkpoint(out) as stage:
        directories = []
        for name, info in entries.items():
            src, dst = base / name, stage / name
            if stat.S_ISDIR(info.st_mode):
                dst.mkdir()
                directories.append(dst)
                continue
            if name == "SHA256SUMS":
                continue
            if name in metadata:
                dst.write_bytes(metadata[name])
            else:
                try:
                    os.link(src, dst)
                    continue
                except OSError:
                    shutil.copyfile(src, dst)
            dst.chmod(0o644)
            fsync_file(dst)
        if "SHA256SUMS" in entries:
            changed = {name: bytes_sha256hex(raw) for name, raw in metadata.items()}
            refresh_checkpoint_sums(base / "SHA256SUMS", stage / "SHA256SUMS", changed)
        for directory in reversed(directories):
            directory.chmod(0o755)
            fsync_dir(directory)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Allocate the prefill activation formats of a URTQ1 checkpoint and write them into its metadata.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prices", type=Path, required=True, help='JSON: {"groups": {group: [leaf]}, "costs": {leaf: {format: loss}}, "latency_ns": '
                    '{group: {"format/format": ns}}, "a16_only": [leaf]}. a16_only: the URTQ1 leaves without a price, such as routed experts')
    ap.add_argument("--formats", nargs="+", default=[A16, "fp8_e4m3", "int8", "nvfp4"], choices=ACTIVATION_FORMATS)
    ap.add_argument("--max-prefill-ms", type=Decimal, required=True, help="time budget of all priced linears in one prefill, exact to 1 ns")
    args = ap.parse_args(argv)
    prices = json.loads(args.prices.read_text())
    latency = {g: {tuple(key.split("/")): ns for key, ns in table.items()} for g, table in prices["latency_ns"].items()}
    modes = allocate(prices["groups"], prices["costs"], latency, args.formats, max_prefill_ns=int(args.max_prefill_ms * 10**6))
    if modes is None:
        ap.error(f"no assignment of {args.formats} fits {args.max_prefill_ms} ms")
    unpriced = prices.get("a16_only", [])
    if set(unpriced) & set(modes):
        ap.error("a leaf of a16_only also has a price")
    write_checkpoint(args.checkpoint, args.out, {**modes, **dict.fromkeys(unpriced, A16)})
    print(json.dumps({"checkpoint": str(args.out), "leaves": {f: list(modes.values()).count(f) for f in args.formats}, "a16_only": len(unpriced)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
