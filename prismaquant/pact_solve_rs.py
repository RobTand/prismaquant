"""PACT search with expanded (v1), interned (v2) or batch requests, and v1 results."""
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
BATCH = "prismaquant.pact_solve.batch_request.v1"
MAX_REQUEST_BYTES = 256 * 1024 * 1024
RESULT = "prismaquant.pact_solve.result.v1"
BATCH_RESULT = "prismaquant.pact_solve.batch_result.v1"
_response = Contract(ValueError, "invalid pact-solve-rs response: ")
_COUNTERS = {"transitions", "coverage_transitions", "tuple_extensions", "peak_states", "pruned_by_bound", "dominance_checks"}
_LEGACY_BATCH = object()  # An engine older than batch requests refused this one.


def _case_wire(problem, goal, limits, baseline):
    plan = problem.plan
    return dict(goal=goal, caps=asdict(problem.caps), limits=asdict(limits),
                baseline=None if baseline is None else [m.index(o) for m, o in zip(plan.blocks, plan._index.select(baseline))])


def _wire(problem, goal, limits, baseline):
    request, position = _plan_wire(problem.plan)
    return request | _case_wire(problem, goal, limits, baseline), position


def _plan_wire(plan):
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
    request = dict(schema=REQUEST,
                   tuple_extensions=plan.tuple_extensions, blocks=[[option(o) for o in menu] for menu in plan.blocks],
                   families=[k[2] for k in ids if k[0] == "family"], prices=[(w, *r) for w, r in map(plan.first_use.__getitem__, ids)],
                   fixed_ids=names(plan.fixed_ids), fixed=(plan.fixed_wire, *plan.fixed_resident),
                   weights=[(w.numerator, w.denominator) for w in plan.phase_weights],
                   placement=dict(fixed=[a + b for a, b in zip(rule.fixed, rule.pool_net)],
                                  charge_activation=rule.charge_activation, non_step_peak=rule.non_step_peak),
                   checkpoints=[(names(k), v) for k, v in plan.checkpoint_ticks.items()],
                   edges=[dict(phase=e.phase, left=endpoint(e.left), right=endpoint(e.right), multiplicity=e.multiplicity,
                               ticks=[(lane(l), lane(r), v) for (l, r), v in e.ticks.items()])
                          for e in plan.edges if not e.equivalent_zero])
    return request, position


def _compact(request, schema=INTERNED):
    # The validated plan fixes member order across every option in a block.
    blocks = request["blocks"]
    members = [[k for k, _ in menu[0]["assignment"]] for menu in blocks]
    formats = sorted({f for menu in blocks for o in menu for _, f in o["assignment"]})
    index = {f: i for i, f in enumerate(formats)}
    return request | dict(schema=schema, assignment_table=dict(members=members, formats=formats),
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


def _legacy_refusal(child):
    """The first request field an older engine refuses, or None. Serde reports it before reading further."""
    if child.returncode != 2 or child.stdout or b"unknown field `" not in child.stderr:
        return None
    match _solver_json(child.stderr):
        case {"schema": "prismaquant.pact_solve.error.v1", "code": "invalid_request", "message": str(message)}:
            return next((f for f in ("assignment_table", "cases") if message.startswith(f"unknown field `{f}`,")), None)
    return None


def _pact_solve_exchange(request):
    """Run the engine on one request. The binary SHA-256 is recorded, never required (Rob, 2026-12-15)."""
    from .rust_engines import locate_engine

    # A pin with no path keeps its old meaning: the pact-solve-rs on PATH.
    if "PACT_SOLVE_RS" not in os.environ and "PACT_SOLVE_RS_SHA256" in os.environ:
        executable = shutil.which("pact-solve-rs")
        if not executable:
            raise ValueError("cannot find pact-solve-rs on PATH or in PACT_SOLVE_RS")
    else:
        executable, _ = locate_engine("pact-solve-rs")
    compact = request["schema"] in (REQUEST, BATCH) and sum(
        len(o["assignment"]) for menu in request["blocks"] for o in menu) > 1
    schema = BATCH if request["schema"] == BATCH else INTERNED
    payload = _encode_solver_request(_compact(request, schema) if compact else request)
    from .io_buffers import sealed_executable
    with Path(executable).open("rb") as source, sealed_executable("pact-solve-rs", source) as program:
        fd = program.fileno()
        digest = chunks_sha256hex(iter(lambda: program.read(FILE_BLOCK_BYTES), b""))

        def run(data):
            return subprocess.run([f"/proc/self/fd/{fd}"], pass_fds=(fd,), input=data, capture_output=True)

        child = run(payload)
        legacy = _legacy_refusal(child)
        if legacy is not None and request["schema"] == BATCH:
            return _LEGACY_BATCH, digest
        # A v1 reader rejects the first key before reading any options. Use the same sealed binary.
        if compact and legacy == "assignment_table":
            child = run(_encode_solver_request(request))
    if child.returncode:
        raise ValueError(f"pact-solve-rs exited {child.returncode}: {child.stderr.decode(errors='replace')[:2000]}")
    if os.environ.get("PACT_SOLVE_RS_PROFILE"):
        sys.stderr.write(child.stderr.decode(errors="replace"))
    return _solver_json(child.stdout), digest


def solve(problem, goal, limits, baseline, reprice):
    request, position = _wire(problem, goal, limits, baseline)
    doc, digest = _pact_solve_exchange(request)
    return _verified_reply(doc, digest, problem, goal, limits, position, reprice)


def solve_batch(items, reprice, *, threads=None):
    """Solve (problem, goal, limits, baseline) items of one plan in one engine run.

    Return one callable per item. Each applies solve's checks to its own reply and returns what solve
    returns, so a caller can treat each item's refusal on its own. One item uses the single request.
    An engine older than batch requests solves each item alone.
    """
    def alone(item):
        return lambda: solve(*item, reprice)

    if len(items) == 1:
        return [alone(items[0])]
    plan = items[0][0].plan
    if any(problem.plan is not plan for problem, *_ in items):
        raise ValueError("a pact-solve-rs batch shares one plan")
    request, position = _plan_wire(plan)
    request |= dict(schema=BATCH, cases=[_case_wire(*item) for item in items])
    if threads is not None:
        request["threads"] = threads
    doc, digest = _pact_solve_exchange(request)
    if doc is _LEGACY_BATCH:
        return [alone(item) for item in items]
    results = doc.get("results") if type(doc) is dict else None
    _response.require(type(doc) is dict and doc.keys() == {"schema", "results"} and doc["schema"] == BATCH_RESULT
                      and type(results) is list and len(results) == len(items)
                      and all(type(r) is dict and type(r.get("case_index")) is int and r["case_index"] == i for i, r in enumerate(results)), "batch schema")
    return [lambda reply=reply, item=item: _verified_reply(
                {k: v for k, v in reply.items() if k != "case_index"}, digest, *item[:3], position, reprice)
            for reply, item in zip(results, items)]


def check_counters(counters, plan, limits, status, contract):
    """Require exact search counters within the limits of a search with this status."""
    contract.require(type(counters) is dict and counters.keys() == _COUNTERS and
                     all(type(v) is int and v >= 0 for v in counters.values()), "counters")
    contract.require(counters["tuple_extensions"] == plan.tuple_extensions and
                     counters["transitions"] + counters["coverage_transitions"] + counters["tuple_extensions"] <= limits.max_transitions
                     and counters["dominance_checks"] <= limits.max_dominance_checks and
                     counters["peak_states"] <= limits.max_states + (status == "search_limit") and
                     counters["pruned_by_bound"] <= counters["transitions"], "budget")


def _verified_reply(doc, digest, problem, goal, limits, position, reprice):
    _response.require(is_sha256hex(digest), "solver binary digest")
    _response.require(type(doc) is dict and doc.keys() == {"schema", "status", "first_refusal", "points", "counters"}
                      and doc["schema"] == RESULT, "schema")
    status, refusal, points, counters = (doc[k] for k in ("status", "first_refusal", "points", "counters"))
    _response.require(status in ("complete", "infeasible", "search_limit", "coverage_error"), "status")
    complete = status in ("complete", "infeasible")
    _response.require(type(points) is list and (status == "complete") == bool(points) and
                      (goal != "optimum" or len(points) <= 1), "point count")
    _response.require(refusal is None if complete else isinstance(refusal, str) and refusal, "refusal")
    check_counters(counters, problem.plan, limits, status, _response)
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
