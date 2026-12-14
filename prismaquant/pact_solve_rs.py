"""PACT search with expanded (v1) or interned (v2) requests and v1 results."""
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
INTERNED = "prismaquant.pact_solve.request.v2"
MAX_REQUEST_BYTES = 256 * 1024 * 1024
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


def _compact(request):
    # The validated plan fixes member order across every option in a block.
    blocks = request["blocks"]
    members = [[k for k, _ in menu[0]["assignment"]] for menu in blocks]
    formats = sorted({f for menu in blocks for o in menu for _, f in o["assignment"]})
    index = {f: i for i, f in enumerate(formats)}
    return request | dict(schema=INTERNED, assignment_table=dict(members=members, formats=formats),
                          blocks=[[o | {"assignment": [index[f] for _, f in o["assignment"]]}
                                   for o in menu] for menu in blocks])


def _encode_solver_request(request):
    payload = DIRECT_ASCII_STRICT.encoded(request)
    if len(payload) > MAX_REQUEST_BYTES:
        raise ValueError(f"pact-solve-rs {request['schema']} needs {len(payload)} bytes, limit {MAX_REQUEST_BYTES}. "
                         "Reduce the block menus.")
    return payload


def _solver_json(data):
    return strict_json_loads(data, duplicate=lambda k: ValueError(f"duplicate solver field {k}"),
                             constant=lambda n: ValueError(f"invalid solver number {n}"))


def _pact_solve_exchange(request):
    from .rust_engines import locate_engine

    # A pin with no path keeps its old meaning: the pact-solve-rs on PATH.
    if "PACT_SOLVE_RS" not in os.environ and "PACT_SOLVE_RS_SHA256" in os.environ:
        executable, pin = shutil.which("pact-solve-rs"), os.environ["PACT_SOLVE_RS_SHA256"]
        if not executable:
            raise ValueError("cannot find pact-solve-rs on PATH or in PACT_SOLVE_RS")
    else:
        executable, pin = locate_engine("pact-solve-rs")
    if not is_sha256hex(pin or ""):
        raise ValueError("Rust PACT requires a trusted binary SHA-256 in PACT_SOLVE_RS_SHA256")
    compact = request["schema"] == REQUEST and sum(
        len(o["assignment"]) for menu in request["blocks"] for o in menu) > 1
    payload = _encode_solver_request(_compact(request) if compact else request)
    from .io_buffers import sealed_executable
    with Path(executable).open("rb") as source, sealed_executable("pact-solve-rs", source) as program:
        fd = program.fileno()
        digest = chunks_sha256hex(iter(lambda: program.read(FILE_BLOCK_BYTES), b""))
        if digest != pin:
            raise ValueError("pact-solve-rs binary SHA-256 mismatch")

        def run(data):
            return subprocess.run([f"/proc/self/fd/{fd}"], pass_fds=(fd,), input=data, capture_output=True)

        child = run(payload)
        # A v1 reader rejects the first key before reading any options. Use the same sealed binary.
        if compact and child.returncode == 2 and not child.stdout and b"unknown field `assignment_table`" in child.stderr:
            match _solver_json(child.stderr):
                case {"schema": "prismaquant.pact_solve.error.v1", "code": "invalid_request", "message": str(message)}:
                    if message.startswith("unknown field `assignment_table`,"):
                        child = run(_encode_solver_request(request))
    if child.returncode:
        raise ValueError(f"pact-solve-rs exited {child.returncode}: {child.stderr.decode(errors='replace')[:2000]}")
    if os.environ.get("PACT_SOLVE_RS_PROFILE"):
        sys.stderr.write(child.stderr.decode(errors="replace"))
    return _solver_json(child.stdout), digest


def solve(problem, goal, limits, baseline, reprice):
    request, position = _wire(problem, goal, limits, baseline)
    doc, digest = _pact_solve_exchange(request)
    _response.require(is_sha256hex(digest), "solver binary digest")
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
