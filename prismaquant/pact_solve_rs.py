"""Version 1 of the standalone PACT search protocol."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_ASCII_STRICT, FILE_BLOCK_BYTES, chunks_sha256hex, is_sha256hex

REQUEST = "prismaquant.pact_solve.request.v1"
RESULT = "prismaquant.pact_solve.result.v1"
_response = Contract(ValueError, "invalid pact-solve-rs response: ")
_COUNTERS = {"transitions", "coverage_transitions", "tuple_extensions", "peak_states", "pruned_by_bound", "dominance_checks"}


def _wire(problem, goal, limits, baseline):
    plan = problem.plan
    ids = sorted(plan.first_use, key=lambda k: (k[0] != "family", k[0], -1 if k[1] is None else k[1], k[2]))
    position = {identity: i for i, identity in enumerate(ids)}
    classes = {}

    def names(values):
        return sorted(position[x] for x in values)

    def lane(key):
        return classes.setdefault(key, len(classes))

    def endpoint(end):
        return {"stock": lane(("stock", end))} if isinstance(end, str) else {"block": end}

    def option(o):
        return dict(assignment=o.assignment, amounts=(o.loss, o.wire, *o.resident), phases=o.block_ticks,
                    peaks=o.scratch_peak + o.activation_peak, needs=names(o.needs),
                    entry=list(map(lane, o.entry)), exit=list(map(lane, o.exit)))

    rule = plan.placement
    request = dict(schema=REQUEST, goal=goal, caps=asdict(problem.caps),
                   limits=asdict(limits),
                   tuple_extensions=plan.tuple_extensions, blocks=[[option(o) for o in menu] for menu in plan.blocks],
                   families=[k[2] for k in ids if k[0] == "family"], prices=[(w, *r) for w, r in map(plan.first_use.__getitem__, ids)],
                   fixed_ids=names(plan.fixed_ids), fixed=(plan.fixed_wire, *plan.fixed_resident),
                   weights=[(w.numerator, w.denominator) for w in plan.phase_weights],
                   placement=dict(fixed=[a + b for a, b in zip(rule.fixed, rule.pool_net)],
                                  charge_activation=rule.charge_activation, non_step_peak=rule.non_step_peak),
                   checkpoints=[(names(k), v) for k, v in plan.checkpoint_ticks.items()],
                   edges=[dict(phase=e.phase, left=endpoint(e.left), right=endpoint(e.right), multiplicity=e.multiplicity,
                               ticks=[(lane(l), lane(r), v) for (l, r), v in e.ticks.items()])
                          for e in plan.edges if not e.equivalent_zero],
                   baseline=None if baseline is None else [m.index(o) for m, o in zip(plan.blocks, plan._index.select(baseline))])
    return request, position


def has_verified_binary() -> bool:
    """Return True when pact-solve-rs is configured via env or published manifest."""
    from .io_buffers import rust_manifest_crate_pin

    if os.environ.get("PACT_SOLVE_RS") and is_sha256hex(os.environ.get("PACT_SOLVE_RS_SHA256", "")):
        return True
    if os.environ.get("PACT_SOLVE_RS") or os.environ.get("PACT_SOLVE_RS_SHA256"):
        return False
    return rust_manifest_crate_pin("pact-solve-rs") is not None


def _pact_solve_exchange(request):
    from .io_buffers import rust_manifest_crate_pin

    executable = os.environ.get("PACT_SOLVE_RS")
    pin = os.environ.get("PACT_SOLVE_RS_SHA256", "")
    if not executable and not pin:
        manifest_pin = rust_manifest_crate_pin("pact-solve-rs")
        if manifest_pin is not None:
            executable, pin = manifest_pin
    if not is_sha256hex(pin):
        raise ValueError("Rust PACT requires a trusted binary SHA-256 in PACT_SOLVE_RS_SHA256")
    executable = executable or shutil.which("pact-solve-rs")
    if not executable:
        raise ValueError("cannot find pact-solve-rs on PATH or in PACT_SOLVE_RS")
    from .io_buffers import sealed_executable
    with Path(executable).open("rb") as source, sealed_executable("pact-solve-rs", source) as program:
        fd = program.fileno()
        digest = chunks_sha256hex(iter(lambda: program.read(FILE_BLOCK_BYTES), b""))
        if digest != pin:
            raise ValueError("pact-solve-rs binary SHA-256 mismatch")
        child = subprocess.run([f"/proc/self/fd/{fd}"], pass_fds=(fd,), input=DIRECT_ASCII_STRICT.encoded(request),
                               capture_output=True)
    if child.returncode:
        raise ValueError(f"pact-solve-rs exited {child.returncode}: {child.stderr.decode(errors='replace')[:2000]}")
    if os.environ.get("PACT_SOLVE_RS_PROFILE"):
        sys.stderr.write(child.stderr.decode(errors="replace"))
    return strict_json_loads(child.stdout, duplicate=lambda k: ValueError(f"duplicate solver field {k}"),
                             constant=lambda n: ValueError(f"invalid solver number {n}")), digest


def solve(problem, goal, limits, baseline, reprice):
    request, position = _wire(problem, goal, limits, baseline)
    doc, digest = _pact_solve_exchange(request)
    _response.require(type(doc) is dict and doc.keys() == {"schema", "status", "first_refusal", "points", "counters"}
                      and doc["schema"] == RESULT, "schema")
    status, refusal, points, counters = (doc[k] for k in ("status", "first_refusal", "points", "counters"))
    _response.require(status in ("complete", "infeasible", "search_limit", "coverage_error"), "status")
    complete = status in ("complete", "infeasible")
    _response.require(type(points) is list and (status == "complete") == bool(points) and
                      (goal != "optimum" or len(points) <= 1), "point count")
    _response.require(refusal is None if complete else isinstance(refusal, str) and refusal, "refusal")
    _response.require(type(counters) is dict and counters.keys() == _COUNTERS and
                      all(type(v) is int and v >= 0 for v in counters.values()), "counters")
    _response.require(counters["tuple_extensions"] == problem.plan.tuple_extensions and
                      counters["transitions"] + counters["coverage_transitions"] + counters["tuple_extensions"] <= limits.max_transitions
                      and counters["dominance_checks"] <= limits.max_dominance_checks and
                      counters["peak_states"] <= limits.max_states + (status == "search_limit") and
                      counters["pruned_by_bound"] <= counters["transitions"], "budget")
    verified = []
    for p in points:
        _response.require(type(p) is dict and p.keys() == {"choices", "vector", "phases", "peaks", "identities"}, "point fields")
        menus = problem.plan.blocks
        choices = p["choices"]
        _response.require(type(choices) is list and len(choices) == len(menus) and
                          all(type(i) is int and 0 <= i < len(m) for m, i in zip(menus, choices)), "whole-block selection")
        assignment = tuple(sorted(pair for m, i in zip(menus, choices) for pair in m[i].assignment))
        total = reprice(problem.plan, assignment)
        expected = dict(choices=choices, vector=total.vector, phases=total.phase_ticks,
                        peaks=total.scratch_peak + total.activation_peak, identities=sorted(position[k] for k in total.identities))
        _response.require(DIRECT_ASCII_STRICT.encoded(p) == DIRECT_ASCII_STRICT.encoded(expected) and problem.caps.admits(total),
                          "signed prices or original caps")
        _response.require(not verified or verified[-1][1].vector < total.vector, "frontier order")
        verified.append((assignment, total))
    return dict(status=status, complete=complete, first_refusal=refusal, solver_binary_sha256=digest, **counters), verified
