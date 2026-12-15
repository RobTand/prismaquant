"""Whole-menu PACT proposals. The largest synthetic menu has 25 fused bindings per lane."""
import json
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import pytest

from prismaquant import pact_v2_binder as binder
from prismaquant.commingling_receipt import _LAYOUT_COMMIT, ComminglingScope, load_commingling_penalties
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from prismaquant.fused_tuple_pruner import EnumeratedTupleCandidate
from prismaquant.pact_exact_v2 import CoverageError, Limits, price_assignment
from prismaquant.pact_v2_binder import (
    BlockOption, OperatorUse, PinnedFile, TraceEdge, WorkloadCaps, WorkloadSpec,
    decode_workload, load_workload_spec, prefill_workload, replay_pareto_v2, solve_and_publish_v2,
)
from prismaquant.select_validated_frontier import measured_rows, select_frontier_point
from tests.pact_v2_fixtures import (
    historical_frontier_inputs,
    BF, BLEND, CELLS, CROSSING, D, FP4, FP8, P, PHASES, TIMES, WIDE, build_menu_case, census_row,
    family_set, member_prices, one_block, op_row, pin, price, receipt_fixture, register,
)

menu = pytest.fixture(build_menu_case)


def best(doc):
    assert doc["status"] == "complete" and doc["complete"] and doc["selection_status"] == "proposal"
    point, = doc["points"]
    assert point["point_id"] == doc["selected_point_id"]
    return point


@pytest.mark.parametrize("objective,spec,cap,winner", [
    ("decode_ms", decode_workload(), "0.135", BF),
    ("prefill_ms", prefill_workload(2048), "0.45804", FP8),
    ("workload_ms", BLEND, CROSSING - Fraction(1, 3_000_000), FP8),
    ("workload_ms", BLEND, CROSSING, BF),
])
def test_three_regimes_and_mixed_menu_inclusion(menu, objective, spec, cap, winner):
    args = dict(objective=objective, workload=spec, caps=replace(WIDE, latency_ms=cap))
    full = menu.run(**args)
    point = best(full)
    assert family_set(point) == {winner}
    assert point["assignment"]["attn.q"] != point["assignment"]["attn.k"]
    pure_losses = []
    for f in TIMES:
        blocks = tuple(tuple(o for o in opts if all(fmt.startswith(f+"_R") for fmt in o.assignment.values()))
                       for opts in menu.schedule.blocks)
        doc = menu.run(schedule=replace(menu.schedule, blocks=blocks), **args)
        if doc["status"] == "infeasible":
            assert doc["points"] == []
        else:
            pure_losses.append(Fraction(best(doc)["loss"], doc["loss_scale"]))
    assert Fraction(point["loss"], full["loss_scale"]) <= min(pure_losses)
    if cap == CROSSING or objective == "prefill_ms":
        assert Fraction(point["workload_ticks"], full["ticks_per_ms"]) == Fraction(cap)
    if objective == "prefill_ms":
        wide = menu.run(**(args | {"caps": WIDE}))
        slower = best(wide)
        assert family_set(slower) == {BF}
        assert Fraction(slower["workload_ticks"], wide["ticks_per_ms"]) == Fraction("1.05374") > Fraction(cap)
        assert Fraction(slower["loss"], wide["loss_scale"]) < Fraction(point["loss"], full["loss_scale"])


def test_prefill_cap_counts_decoded_storage_once_across_phases(menu):
    cap = replace(WIDE, latency_ms="0.72")
    args = dict(objective="prefill_ms", workload=prefill_workload(2048))
    loose = best(menu.run(**args, caps=cap))
    assert family_set(loose) == {FP8}
    assert loose["resident_by_rank"] == [loose["wire_bytes"] + 3 * (CELLS + 4096)]
    tight = best(menu.run(**args, caps=replace(cap, resident=(cap.wire,))))
    assert family_set(tight) == {FP4}
    blended = best(menu.run(objective="workload_ms", workload=BLEND,
                            caps=replace(WIDE, latency_ms=CROSSING - Fraction(1, 3_000_000))))
    assert blended["resident_by_rank"] == loose["resident_by_rank"]
    one_copy = replace(cap, resident=(cap.wire + CELLS + 4096,))
    mixed = best(menu.run(**args, caps=one_copy))
    assert mixed["assignment"]["attn.out"].startswith(FP8) and family_set(mixed) == {FP4, FP8}


def test_mixed_zero_and_nonzero_pairs_keep_the_exact_directed_edge_prices(menu):
    bf, fp8, fp4 = [(f"{f}/kernel", f"{D}/decoder") for f in (BF, FP8, FP4)]
    expected = dict.fromkeys(product((bf, fp8, fp4), repeat=2), 0)
    expected[bf, fp8], expected[fp8, bf] = -19, 37
    for row in menu.wire["boundary_rows"]:
        if row["phase"] == D:
            row["price"] = price(expected[tuple(row["left"]), tuple(row["right"])])
    edge, = menu.plan(decode_workload()).edges
    assert not edge.equivalent_zero and edge.ticks == expected


def test_zero_phases_signed_boundaries_and_unshifted_price(menu):
    # A third, zero-count M has no receipt, trace or prices.
    spec = WorkloadSpec("token", 7, ((2048, 2), (999, 0), (1, 3)))
    edge = menu.schedule.edges[P][0]
    for row in menu.wire["boundary_rows"]:
        if row["phase"] == P:
            sign = -1 if row["left"][0].startswith(BF) else 1
            row["price"] = price(sign * 151)
    menu.schedule = replace(menu.schedule, edges={D: (edge,), P: (replace(edge, multiplicity=3),)})
    plan = menu.plan(spec)
    assert plan.phase_weights == (Fraction(2, 7), Fraction(3, 7))
    prefill, decode = plan.edges
    assert decode.phase == 1 and decode.equivalent_zero and not decode.ticks
    assert prefill.phase == 0 and not prefill.equivalent_zero and len(prefill.ticks) == 9
    for left, right, delta in ((BF, FP8, -151), (FP8, BF, 151)):
        assignment = tuple(sorted(pair for opts, f in zip(plan.blocks, (left, right))
                                  for pair in next(o for o in opts if o.assignment[0][1].startswith(f)).assignment))
        total = price_assignment(plan, assignment)
        d = Fraction(TIMES[left][0]) + Fraction(TIMES[right][0]) + Fraction(20_000, 10**6)
        p = Fraction(TIMES[left][1]) + Fraction(TIMES[right][1]) + Fraction(20_000 + 3*delta, 10**6)
        assert total.phase_ticks == (p * 7_000_000, d * 7_000_000)
        assert total.workload_ticks == (2*p + 3*d) * 1_000_000
    doc = menu.run(workload=spec, objective="workload_ms", caps=replace(WIDE, latency_ms=3))
    assert doc["ticks_per_ms"] == 7_000_000 and best(doc)["breakdown"]["edges"][1]["equivalent_zero"]
    assert doc["phase_labels"] == [P, D]


def test_unreachable_or_inactive_missing_rows_and_reachable_holds(menu):
    bf = tuple(tuple(o for o in opts if all(v.startswith(BF) for v in o.assignment.values())) for opts in menu.schedule.blocks)
    menu.wire["boundary_rows"] = [r for r in menu.wire["boundary_rows"]
                                  if r["phase"] == D and r["left"][0] == r["right"][0] == BF + "/kernel"]
    menu.wire["checkpoint_rows"] = [r for r in menu.wire["checkpoint_rows"] if r["phase"] == D and r["active_set"] == (BF,)]
    assert family_set(best(menu.run(schedule=replace(menu.schedule, blocks=bf)))) == {BF}
    for row in (menu.wire["boundary_rows"][0], menu.wire["checkpoint_rows"][0]):
        row["price"] = price(0, hold=True)
    doc = menu.run(caps=replace(WIDE, wire=0))
    assert doc["status"] == "coverage_error" and doc["points"] == [] and not doc["complete"]
    assert all(s in doc["first_refusal"] for s in ("edge", "active_set", "hold", "missing"))


def test_replay_3d_frontier_bytes_from_292083c93(tmp_path):
    args = historical_frontier_inputs(tmp_path)
    raw = (Path(__file__).parent / "fixtures/pact_v2_frontier_292083c93.json").read_bytes()
    doc = json.loads(raw)
    assert [(p["loss"], p["wire_bytes"]) for p in doc["points"]] == [(0, 1), (1, 0)]
    assert doc["counters"]["dominance_checks"] == 0
    point = doc["points"][1]
    digest = "55191882152f918e2536661e83f4c93338f773cc53701cc942359706fee3ffc9"
    check = replay_pareto_v2(doc, raw, digest, point_id=point["point_id"], **args)
    assert check.assignment_sha256 == DIRECT_ASCII_STRICT.sha256({"x": BF+"_R512"})


def _cached_inputs(root, inputs):
    scope = pin(root, "scope", inputs["expected_scope"])
    cache = binder.ReplayBindingCache(inputs["receipt"], inputs["schedule"], scope)
    return inputs | dict(expected_scope=scope, replay_cache=cache)


def test_unhashed_pins_bind_the_same_plan_and_record_null_digests(menu):
    cached = _cached_inputs(menu.root, menu.inputs())
    pins = {key: replace(cached[key], sha256=None) for key in ("receipt", "schedule", "expected_scope")}
    cache = binder.ReplayBindingCache(pins["receipt"], pins["schedule"], pins["expected_scope"])
    doc = solve_and_publish_v2(**(cached | pins | dict(replay_cache=cache)))
    assert (doc["receipt_sha256"], doc["schedule_sha256"]) == (None, None)
    assert doc["points"] == solve_and_publish_v2(**cached)["points"]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replace(pins["receipt"], sha256="0" * 64).read_json()


def _paired_menus(root, latency_ms):
    """14 binary menus. A costs 1 wire byte and 2 us, B costs 2 bytes and 1 us, and A has less loss.

    With 21 bytes and 21 us, all-A and all-B fail and only seven of each fits. The bounded witness sample
    of verify_frontier_v2 tries only uniform rows, so it cannot see that mix.
    """
    wire = receipt_fixture(root)
    blocks = []
    for i in range(14):
        name, menu = f"m{i}", []
        for loss, size, us, rung in ((0, 1, 2, 1024), (1, 2, 1, 512)):
            register(wire, f"{name}/{rung}", op_row(BF, name, (name,), (rung,)))
            menu.append(BlockOption({name: BF + f"_R{rung}"}, loss, size, {D: f"0.00{us}"},
                                    (OperatorUse(f"{name}/{rung}", name, (name,)),), (0,), (0,), (0,)))
        blocks.append(tuple(menu))
    edges = tuple(TraceEdge(f"m{i}->m{i + 1}", i, i + 1) for i in range(13))
    lane = wire["scope"]["operators"]["m0/1024"]["launches"][D]
    wire["boundary_rows"] = [dict(phase=D, edge=e.edge_id, left=lane, right=lane, price=price(0)) for e in edges]
    wire["checkpoint_rows"] = [dict(phase=D, active_set=[BF], price=price(0))]
    case = one_block(root, wire, blocks[0][0], blocks=tuple(blocks), edges={D: edges, P: ()})
    return case.inputs(caps=WorkloadCaps(21, None, None, latency_ms))


def test_verify_searches_to_prove_a_recorded_infeasibility(tmp_path):
    inputs = _paired_menus(tmp_path, "0.021")
    doc = solve_and_publish_v2(**inputs)
    assert best(doc)["loss"] == 7
    tampered = doc | dict(status="infeasible", points=[], selected_point_id=None)
    raw = DIRECT_ASCII_STRICT.encoded(tampered)
    with pytest.raises(ValueError, match="feasible point"):
        binder.verify_frontier_v2(tampered, raw, bytes_sha256hex(raw), point_id=None, **inputs)
    inputs = _paired_menus(tmp_path, "0.020")
    doc = solve_and_publish_v2(**inputs)
    assert (doc["status"], doc["points"], doc["independent_python_verified"]) == ("infeasible", [], True)
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    assert binder.verify_frontier_v2(doc, raw, bytes_sha256hex(raw), point_id=None, **inputs) == ()


def test_replay_binding_scales_weighted_signed_prices_exactly(menu):
    for edge in menu.wire["boundary_rows"]:
        edge["price"] = price(-19)
    inputs = menu.inputs(workload=BLEND, objective="workload_ms")
    cached = _cached_inputs(menu.root, inputs)
    plans = []
    # The base scale includes the weight denominator 3. The cap still triples the value LCM.
    for cap, scale in [(None, 3_000_000), ("1.5", 3_000_000), ("4/3", 9_000_000), ("5/3", 9_000_000)]:
        change = dict(caps=replace(WIDE, latency_ms=cap))
        expected = solve_and_publish_v2(**(inputs | change))
        doc, binding, _ = binder._solve_document(**(cached | change))
        assert doc["ticks_per_ms"] == scale
        assert best(doc)["breakdown"]["edges"][0]["ticks"] == -19 * (scale // 1_000_000)
        assert DIRECT_ASCII_STRICT.encoded(solve_and_publish_v2(**(cached | change))) == DIRECT_ASCII_STRICT.encoded(expected)
        plans.append(binding.problem.plan)
    assert plans[0] is plans[1] and plans[2] is plans[3] and plans[0] is not plans[2]
    for token in (True, "NaN", "1e19", "1e-19", float("inf")):
        change = dict(caps=replace(WIDE, latency_ms=token))
        with pytest.raises(ValueError) as original:
            solve_and_publish_v2(**(inputs | change))
        with pytest.raises(ValueError) as shared:
            solve_and_publish_v2(**(cached | change))
        assert str(shared.value) == str(original.value)


def test_cached_replay_checks_pins_workload_and_binding_policy(tmp_path):
    inputs = _cached_inputs(tmp_path, historical_frontier_inputs(tmp_path))
    workload = pin(tmp_path, "workload", asdict(inputs["workload"]))
    doc = solve_and_publish_v2(**(inputs | dict(workload=workload)))
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    digest = bytes_sha256hex(raw)

    def replay(**changes):
        return replay_pareto_v2(doc, raw, digest, point_id=None, **(inputs | dict(workload=workload) | changes))

    assert [r.assignment_sha256 for r in replay()] == [DIRECT_ASCII_STRICT.sha256({"x": BF + f"_R{q}"}) for q in (1024, 512)]
    for field in ("receipt", "schedule", "expected_scope"):
        for change in (dict(path=tmp_path / "other"), dict(sha256="0" * 64)):
            with pytest.raises(ValueError, match="^replay receipt, schedule or scope pin differs$"):
                replay(**{field: replace(inputs[field], **change)})
    with pytest.raises(ValueError, match="unattested execution mode"):
        replay(mode="other")
    workload.path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replay()
    with pytest.raises(ValueError, match="frontier SHA-256 mismatch"):
        replay_pareto_v2(doc, raw + b" ", digest, point_id=None, **inputs)

    def solve(**changes):
        return binder._solve_document(**(inputs | changes))

    base = solve()[1].problem.plan
    assert solve(objective="workload_ms")[1].problem.plan is not base
    assert solve(objective="workload_ms", workload=prefill_workload(2048))[0]["status"] == "coverage_error"
    assert "positive active phase timings" in solve(max_loss_rel=0)[0]["first_refusal"]
    assert solve(format_check=str)[1].problem.plan is not base

    def reject(fmt):
        raise ValueError("excluded")

    refused = solve(format_check=reject)[0]
    assert refused["status"] == "coverage_error" and refused["first_refusal"] == f"{BF}_R1024: excluded"


def test_cached_replay_preserves_plan_validation_refusal(menu):
    invalid = replace(menu.schedule, placement=replace(menu.schedule.placement, fixed=(-1,)))
    inputs = menu.inputs(schedule=invalid)
    expected = solve_and_publish_v2(**inputs)
    assert expected["status"] == "coverage_error" and expected["ticks_per_ms"] == 1_000_000
    assert solve_and_publish_v2(**_cached_inputs(menu.root, inputs)) == expected


def test_replay_non_first_frontier_point_and_refuse_each_changed_input(menu):
    workload = pin(menu.root, "workload", asdict(BLEND))
    args = menu.inputs(objective="workload_ms", workload=workload, caps=replace(WIDE, latency_ms=3), goal="frontier")
    doc = solve_and_publish_v2(**args)
    assert doc["workload_sha256"] == DIRECT_ASCII_STRICT.sha256(doc["workload"]) != workload.sha256
    assert doc["workload_file_sha256"] == workload.sha256
    assert doc["selected_point_id"] is None and len(doc["points"]) > 1
    point = doc["points"][1]
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    digest = bytes_sha256hex(raw)
    def replay(**changes):
        return replay_pareto_v2(doc, raw, digest, point_id=point["point_id"], **(args | changes))
    assert replay().assignment_sha256 == DIRECT_ASCII_STRICT.sha256(point["assignment"])
    with pytest.raises(ValueError, match="no point"):
        replay_pareto_v2(doc, raw, digest, point_id="0"*64, **args)
    with pytest.raises(ValueError, match="scope.timing_rule"):
        replay(expected_scope=args["expected_scope"] | {"timing_rule": "other"})
    for changed in (dict(caps=replace(args["caps"], wire=WIDE.wire+1)), dict(limits=Limits(max_states=12345)),
                    dict(workload=pin(menu.root, "changed", asdict(replace(BLEND, denominator=4))))):
        with pytest.raises(ValueError, match="replay differs"):
            replay(**changed)
    for name in ("workload", "receipt", "schedule"):
        source = args[name]
        original = source.path.read_bytes()
        source.path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="SHA-256|expected_sha256"):
            replay()
        # Even equivalent JSON under a newly supplied digest changes the bound input.
        with pytest.raises(ValueError, match="replay differs"):
            replay(**{name: replace(source, sha256=bytes_sha256hex(original+b"\n"))})
        source.path.write_bytes(original)
    with pytest.raises(ValueError, match="frontier SHA-256"):
        replay_pareto_v2(doc, raw, "0"*64, point_id=point["point_id"], **args)
    doc["points"][1]["wire_bytes"] += 1
    with pytest.raises(ValueError, match="opened v2 file"):
        replay()
    with pytest.raises(ValueError, match="replay differs"):
        tampered = DIRECT_ASCII_STRICT.encoded(doc)
        replay_pareto_v2(doc, tampered, bytes_sha256hex(tampered), point_id=point["point_id"], **args)


def test_proposals_preserve_measured_selection_and_limits(menu):
    doc = menu.run()
    assert doc["schema"] == "prismaquant.pact_frontier.v2" and doc["time_claim"] == "operator_sum_proposal"
    assert doc["workload_sha256"] == DIRECT_ASCII_STRICT.sha256(doc["workload"]) and doc["workload_file_sha256"] is None
    assert measured_rows(doc["points"]) == []
    with pytest.raises(ValueError, match="no finite measured"):
        select_frontier_point(doc["points"], mode="budget", budget_bytes=WIDE.wire)
    path = menu.root / "measured.json"
    path.write_text(json.dumps({"assignment": doc["points"][0]["assignment"]}))
    measured = dict(doc["points"][0], path=str(path), kl=0.01, bpp=4.0,
                    bpp_scope="body_assignment_tensor_payload", whole_artifact_upper_bound_bytes=100)
    with pytest.raises(ValueError, match="no measured allocation fits"):
        select_frontier_point([measured], mode="budget", budget_bytes=99)
    selected, _ = select_frontier_point([measured], mode="budget", budget_bytes=100)
    assert selected["assignment_sha256"] == measured["assignment_sha256"]
    for changed in (dict(objective="energy"), dict(mode="cuda_graph"), dict(goal="energy"),
                    dict(objective="decode_ms", workload=BLEND),
                    dict(objective="prefill_ms", workload=WorkloadSpec("step", 2, ((2048, 1),)))):
        with pytest.raises(ValueError, match="unsupported|unattested|requires"):
            menu.run(**changed)
    limited = menu.run(limits=Limits(max_transitions=1))
    assert limited["status"] == "search_limit" and limited["points"] == [] and not limited["complete"]


@pytest.mark.parametrize("unit,den,phases", [
    ("batch", 1, [[1, 1]]), ("step", True, [[1, 1]]), ("step", 0, [[1, 1]]), ("token", 1, []),
    ("step", 1, [[1, 0]]), ("step", 1, [[1, -1]]), ("request", 1, [[1, 3], [1, 0]]),
    ("step", 1, [[1, 1.0]]), ("step", 1, [[True, 1]]), ("step", 1, [[0, 1]]),
])
def test_load_exact_workload_refuses_invalid_inputs(tmp_path, unit, den, phases):
    src = pin(tmp_path, "spec", dict(unit=unit, denominator=den, phases=phases))
    with pytest.raises(ValueError, match="workload"):
        load_workload_spec(src.path, expected_sha256=src.sha256)


def test_workload_hashes_the_bytes_it_parses(tmp_path, monkeypatch):
    src = pin(tmp_path, "workload", asdict(BLEND))
    read = Path.read_bytes
    def swap_after_open(path):
        data = read(path)
        path.write_bytes(b"{}")
        return data
    monkeypatch.setattr(Path, "read_bytes", swap_after_open)
    assert load_workload_spec(src.path, expected_sha256=src.sha256) == BLEND
    assert read(src.path) == b"{}"
    with pytest.raises(ValueError, match="SHA-256"):
        load_workload_spec(src.path, expected_sha256=src.sha256)


@pytest.mark.parametrize("objective,shorthand,m", [("decode_ms", decode_workload, 8), ("prefill_ms", prefill_workload, 1024)])
def test_single_phase_objectives_use_the_receipts_m(tmp_path, objective, shorthand, m):
    wire = receipt_fixture(tmp_path)
    scope = wire["scope"]
    register(wire, "a", op_row(BF, "a", ("a",), (1024,)))
    wire["checkpoint_rows"] = [dict(phase=D, active_set=[BF], price=price(0))]
    option = BlockOption({"a": BF+"_R1024"}, 1, 8, {D: 1}, (OperatorUse("a", "a", ("a",)),), (8,), (0,), (0,))
    args = dict(workload=shorthand(m), objective=objective)
    missing = one_block(tmp_path, wire, option).run(**args)
    assert (missing["status"], missing["points"]) == ("coverage_error", [])
    assert f"M={m} requires exactly one attested phase" in missing["first_refusal"]
    scope["phases"] = PHASES | {D: PHASES[D] | {"M": m}}
    if objective == "decode_ms":
        prefill = one_block(tmp_path, wire, option)
        for spec in (shorthand(m), WorkloadSpec("step", 1, ((m, 1),))):
            refused = prefill.run(workload=spec, objective=objective)
            assert (refused["status"], refused["points"]) == ("coverage_error", [])
        refused = prefill.run(workload=shorthand(m), objective="workload_ms")
        assert (refused["status"], refused["points"]) == ("coverage_error", [])
        assert refused["workload"]["decode_only"] is True
        with pytest.raises(CoverageError, match="M=8 requires exactly one attested phase"):
            prefill.plan(shorthand(m))
        scope["phases"][D]["batch_size"] = m
        decode = one_block(tmp_path, wire, option)
        refused = decode.run(objective="prefill_ms", workload=prefill_workload(m))
        assert (refused["status"], refused["points"]) == ("coverage_error", [])
        assert "M=8 requires exactly one attested phase" in refused["first_refusal"]
        with pytest.raises(ValueError, match="prefill_ms requires"):
            decode.run(objective="prefill_ms", workload=decode_workload(m))
    doc = one_block(tmp_path, wire, option).run(**args)
    assert doc["phase_labels"] == [D] and best(doc)["workload_ticks"] == doc["ticks_per_ms"]
    for invalid in (True, False, 0, -1, 1.5):
        with pytest.raises(ValueError, match="positive M"):
            shorthand(invalid)


@pytest.mark.parametrize("time_source", ["measured_whole_tuple", "lane_additive_fused_v1"])
def test_whole_tuple_times_refuse_site_residuals(time_source):
    members = ("gate", "up")
    site = {D: (("physical_input", members, ("shared", "shared")),)}
    physical = dict(operators=(OperatorUse("gate_up", "joined", members),), scratch_peak=(0,), activation_peak=(0,))
    assignment = dict.fromkeys(members, BF+"_R1024")
    with pytest.raises(ValueError, match="isolated"):
        BlockOption(assignment, 1, 8, {D: 1}, resident_bytes=(8,), time_source=time_source, sites=site, **physical)
    candidate = EnumeratedTupleCandidate(tuple(assignment.items()), 1, 8, (8,), (1,), "lane", time_source)
    with pytest.raises(ValueError, match="isolated"):
        BlockOption.from_fused(candidate, phases=(D,), loss_scale=1, ticks_per_ms=1, sites=site, **physical)


def test_two_input_aliases_on_one_rank_require_a_priced_edge(tmp_path):
    wire = receipt_fixture(tmp_path)
    options = []
    for name, roles, alias, family in (("qkv", ("q", "k", "v"), "x", BF), ("o_proj", ("o",), "y", FP8)):
        register(wire, name, op_row(family, name, roles, (1024,)*len(roles), alias=alias))
        options.append(BlockOption(dict.fromkeys(roles, family+"_R1024"), 0, 8, {D: "0.01"},
                                   (OperatorUse(name, name, roles),), None, (0,), (0,), non_decoded_resident=(8,)))
    qkv, out = options
    joined = replace(qkv, assignment=qkv.assignment | out.assignment, operators=qkv.operators + out.operators,
                     phase_ms={D: "0.02"})
    wire["checkpoint_rows"] = [dict(phase=D, active_set=[BF, FP8], price=price(0))]
    case = one_block(tmp_path, wire, joined)
    with pytest.raises(ValueError, match="input alias"):
        case.plan(decode_workload())
    edge = TraceEdge("qkv->o_proj", 0, 1)
    case.schedule = replace(case.schedule, blocks=((qkv,), (out,)), edges={D: (edge,)})
    missing = case.run()
    assert missing["status"] == "coverage_error" and edge.edge_id in missing["first_refusal"]
    ops = wire["scope"]["operators"]
    wire["boundary_rows"] = [dict(phase=D, edge=edge.edge_id, left=ops["qkv"]["launches"][D],
                                  right=ops["o_proj"]["launches"][D], price=price(17))]
    assert best(case.run())["phase_ticks"] == [20_017]


@pytest.mark.parametrize("fused", [False, True])
def test_signed_site_residual_and_hold_for_fused_and_split_readers(tmp_path, fused):
    wire = receipt_fixture(tmp_path)
    key = "physical_input", ("gate", "up"), ("shared", "shared")
    for name in key[1]:
        register(wire, name, op_row(BF, name, (name,), (1024,)))
    register(wire, "gate_up", op_row(BF, "joined", key[1], (1024, 1024)))
    operators = ((OperatorUse("gate_up", "joined", key[1]),) if fused else
                 tuple(OperatorUse(name, name, (name,)) for name in key[1]))
    option = BlockOption(dict.fromkeys(key[1], BF+"_R1024"), "1/6", 20, {D: "1/3"}, operators, (20,),
                         (4,), (6,), sites={D: (key,)})
    wire["site_rows"] = [dict(phase=D, site=key[0], readers=key[1], aliases=key[2], price=price(-19))]
    wire["checkpoint_rows"] = [dict(phase=D, active_set=[BF], price=price(11))]
    case = one_block(tmp_path, wire, option)
    cap = WorkloadCaps(20, (20,), (30,), Fraction(1, 3) - Fraction(8, 10**6))
    doc = case.run(caps=cap)
    point = best(doc)
    assert (doc["ticks_per_ms"], doc["loss_scale"]) == (3_000_000, 6)
    assert (point["phase_ticks"], point["workload_ticks"], point["loss"]) == ([999_976], 999_976, 1)
    block, = point["breakdown"]["blocks"]
    assert (block["isolated_ticks"], block["site_ticks"], block["block_ticks"]) == ([1_000_000], [{key[0]: -57}], [999_943])
    assert point["breakdown"]["checkpoint_ticks"] == [33]
    finer = case.inputs(caps=replace(cap, latency_ms="3/7"))
    scaled = solve_and_publish_v2(**_cached_inputs(tmp_path, finer))
    assert scaled == solve_and_publish_v2(**finer)
    assert best(scaled)["breakdown"]["blocks"][0]["site_ticks"] == [{key[0]: -399}]
    assert case.run(caps=replace(cap, placement=(29,)))["status"] == "infeasible"
    wire["site_rows"][0]["price"] = price(0, hold=True)
    refused = case.run(caps=replace(cap, wire=0))
    assert refused["status"] == "coverage_error" and refused["points"] == []
    assert f"{D} site" in refused["first_refusal"] and "hold" in refused["first_refusal"]
    measured = replace(option, time_source="measured_whole_tuple", sites={}, phase_ms={D: Fraction(999_943, 3_000_000)})
    from tests.pact_timing_fixtures import pin_measured_tuples
    wire["ticks_per_ms"] = 3_000_000
    wire["checkpoint_rows"][0]["price"] = price(33)
    capture = (D, [u.operator for u in operators], 999_943)
    pin_measured_tuples(tmp_path, wire, [capture])
    whole = best(case.run(caps=cap, schedule=replace(case.schedule, blocks=((measured,),))))
    assert whole["phase_ticks"] == point["phase_ticks"] and whole["breakdown"]["blocks"][0]["site_ticks"] == [{}]
    parts = [(D, ["gate"], 400_000), (D, ["up"], 600_000)]
    wire["site_rows"][0]["price"] = price(-57)
    repinned = replace(option, phase_ms=measured.phase_ms)
    for observations, refusal in (([capture], "whole-tuple timing differs"),
                                  ([capture, *parts], "isolated reader timings differ"),
                                  (parts, "isolated reader timings differ")):
        pin_measured_tuples(tmp_path, wire, observations)
        priced, = best(case.run(caps=cap))["breakdown"]["blocks"]
        assert (priced["isolated_ticks"], priced["block_ticks"]) == ([1_000_000], [999_943])
        refused = case.run(caps=cap, schedule=replace(case.schedule, blocks=((repinned,),)))
        assert refused["status"] == "coverage_error" and refusal in refused["first_refusal"]


def test_full_census_preserves_rank_ownership_and_charges_shared_backings_once(tmp_path):
    wire = receipt_fixture(tmp_path, ranks=2)
    wire["inventory_basis"] = "resident_tensors"
    backings = []
    opts = []
    for name in ("left", "right"):
        uses = []
        for rank in range(2):
            key = f"{rank}/{name}"
            register(wire, key, op_row(BF, name, (name,), (1024,), rank=rank, alias=f"rank{rank}.input"))
            uses.append(OperatorUse(key, name, (name,)))
            backings.append(census_row(rank, name, (5, 9)[rank], [(key, name, "weight")]))
        opts.append(BlockOption({name: BF+"_R1024"}, 1, 10, {D: 0, P: 0}, tuple(uses), (16, 22), (1, 2), (3, 4)))
    register(wire, "norm", op_row(BF, "norm", ("norm",), (1024,)))
    backings.append(census_row(0, "norm.weight", 7, [("norm", "norm", "weight")]))
    register(wire, "unused_rung", op_row(BF, "left", ("left",), (768,)))
    backings.append(census_row(0, "unused.weight", 101, [("unused_rung", "left", "weight")]))
    for rank, size in enumerate((11, 13)):
        owners = [(f"{rank}/{n}", n, "table") for n in ("left", "right")]
        if rank == 0:
            owners.append(("norm", "norm", "table"))
        backings.append(census_row(rank, "workspace", size, owners))
    scope = wire["scope"]
    scope_digest = ComminglingScope.parse(scope).digest()
    census = pin(tmp_path, "census", dict(scope_sha256=scope_digest, modules={k: op["modules"] for k, op in scope["operators"].items()},
                 backings=[{k: v for k, v in b.items() if k != "evidence"} for b in backings]))
    wire["evidence"]["resident_tensors"] = dict(path=census.path.name, sha256=census.sha256, byte_count=census.path.stat().st_size)
    wire["resident_inventory"] = [dict(b, evidence="resident_tensors") for b in backings]
    edge = TraceEdge("left -> right", 0, 1)
    for p in PHASES:
        lane = scope["operators"]["0/left"]["launches"][p]
        wire["boundary_rows"].append(dict(phase=p, edge=edge.edge_id, left=lane, right=lane, price=price(0)))
        wire["checkpoint_rows"].append(dict(phase=p, active_set=[BF], price=price(0)))
    # Rank 0 has 7 fixed weight bytes, 11 shared workspace bytes, and 2 bytes outside the census.
    case = one_block(tmp_path, wire, opts[0], blocks=tuple((o,) for o in opts), edges=dict.fromkeys(PHASES, (edge,)),
                     fixed_resident=(20, 0))
    args = dict(workload=BLEND, objective="workload_ms", caps=WorkloadCaps(20, (30, 31), (34, 37), 0))
    point = best(case.run(**args))
    assert (point["resident_by_rank"], point["placement_by_rank"], point["wire_bytes"]) == ([30, 31], [34, 37], 20)
    assert point["breakdown"]["fixed_resident"] == [9, 0]
    assert point["breakdown"]["first_use"] == [
        [["backing", 0, "workspace"], 0, [11, 0]], [["backing", 1, "workspace"], 0, [0, 13]], [["family", None, BF], 0, [0, 0]]]
    assert case.run(**(args | {"caps": replace(args["caps"], resident=(30, 30))}))["status"] == "infeasible"
    short = case.run(**args, schedule=replace(case.schedule, fixed_resident=(17, 100)))
    assert short["status"] == "coverage_error" and "fixed resident" in short["first_refusal"]
    for changed in (replace(opts[0], operators=opts[0].operators[:1]), replace(opts[0], resident_bytes=(5, 9))):
        refused = case.run(**args, schedule=replace(case.schedule, blocks=((changed,), (opts[1],))))
        assert (refused["status"], refused["points"]) == ("coverage_error", [])


def test_fixed_stock_trace_uses_executed_pair_and_direction(tmp_path):
    wire = receipt_fixture(tmp_path)
    stock = op_row("stock", "native", ("native",), (1,))
    register(wire, "native", stock)
    lane, sample = stock["launches"][D], ["vllm.sample", "cuda"]
    wire["scope"]["fixed_launches"] = {D: [sample], P: []}
    edge = TraceEdge("sampler->native", "sampler", 0, 2)
    wire["boundary_rows"] = [dict(phase=D, edge=edge.edge_id, left=sample, right=lane, price=price(-7))]
    wire["checkpoint_rows"] = [dict(phase=D, active_set=["stock"], price=price(13))]
    raw = BlockOption({"native": "BF16"}, 0, 8, {D: "0.001"}, (OperatorUse("native", "native", ("native",)),),
                      (8,), (0,), (0,))
    case = one_block(tmp_path, wire, raw, edges={D: (edge,)}, fixed_launches={D: {"sampler": sample}})
    point = best(case.run())
    assert point["phase_ticks"] == [999] and point["breakdown"]["edges"][0]["ticks"] == -14
    assert point["breakdown"]["edges"][0]["launches"] == [sample, lane]
    assert point["breakdown"]["first_use"] == [[["family", None, "stock"], 0, [0]]]
    wire["boundary_rows"][0].update(left=lane, right=sample)
    error = case.run()
    assert error["status"] == "coverage_error" and "missing" in error["first_refusal"]


def test_fused_lane_model_binds_rungs_in_physical_role_order(tmp_path):
    wire = receipt_fixture(tmp_path)
    op = op_row(BF, "qk", ("q", "k"), (1024, 1024))
    register(wire, "fused", op)
    for role, rung in (("q", 1536), ("k", 512)):
        register(wire, role, op_row(BF, role, (role,), (rung,)))
    site = "qk.input", ("q", "k"), ("shared", "shared")
    wire["site_rows"] = [dict(phase=D, site=site[0], readers=site[1], aliases=site[2], price=price(-7))]
    wire["scope"]["required_fused_strata"] = ["corner"]
    lane = op["launches"][D]
    model = dict(kind="lane_additive_fused_v1", predicate="executed_lane_and_role_rungs_v1", operator="fused", phase=D,
                 lane=lane, reference_tuple=[1024, 1024], reference_ticks=120, covered_rungs=[[1024, 1536], [1024, 512]],
                 role_deltas=[[dict(rung=q, delta_ticks=t, lane=lane) for q, t in terms]
                              for terms in (((1024, 0), (1536, 12)), ((1024, 0), (512, -17)))],
                 held_out=[dict(stratum="corner", q=[1536, 512], lane=lane, observed_interval_ticks=[114, 116],
                                aa_band_ticks=1, aa_evidence="trials")], evidence="trials")
    from tests.pact_timing_fixtures import pin_dense_controls
    pin_dense_controls(tmp_path, wire, model, [([1024,1024],120), ([1536,1024],132), ([1024,512],103)])
    wire["fused_models"] = [model]
    wire["checkpoint_rows"] = [dict(phase=D, active_set=[BF], price=price(0))]
    use = OperatorUse("fused", "qk", ("q", "k"))
    raw = BlockOption({"k": BF+"_R512", "q": BF+"_R1536"}, 7, 88, {D: "0.000115"}, (use,), (88,), (0,), (0,))
    case = one_block(tmp_path, wire, raw)
    assert best(case.run())["phase_ticks"] == [115]
    split = replace(raw, phase_ms={D: "0.000122"}, sites={D: (site,)})
    assert best(case.run(schedule=replace(case.schedule, blocks=((split,),))))["phase_ticks"] == [115]
    for changed in (replace(raw, operators=(replace(use, members=("k", "q")),)), replace(raw, phase_ms={D: "0.00012"}),
                    replace(raw, sites={D: (site,)}),
                    replace(raw, assignment=dict.fromkeys(("q", "k"), BF+"_R1024"), time_source="lane_additive_fused_v1")):
        refused = case.run(schedule=replace(case.schedule, blocks=((changed,),)))
        assert refused["status"] == "coverage_error" and refused["points"] == []


def test_legacy_gb10_receipt_refuses_and_schema_adaptation_preserves_live_holds(tmp_path):
    """Adapt decode-once from JSON true to "1". Keep the live GB10 hold prices in a two-operator, decoded-copy scope."""
    with ZipFile(Path(__file__).parent / "fixtures/pact_gb10_f5qTz87xcBy.zip") as bundle:
        bundle.extractall(tmp_path)
    source = PinnedFile(tmp_path / "commingling_penalties.json", "6cd3f50012066066970f5dc9a01331b4dd801e0e04f32403b973c3f578888694")
    original = source.read_json()
    assert original["scope"]["tessera_e4m3_decode_once"] is True
    with pytest.raises(ValueError, match="invalid tessera_e4m3_decode_once"):
        load_commingling_penalties(source.path, expected_sha256=source.sha256, expected_scope=original["scope"])
    phase = "M1"
    labels = ("T8/mlp.down_proj", "T16/self_attn.qkv_proj")
    modules = ("model.layers.0.mlp.down_proj", "model.layers.1.self_attn.qkv_proj")
    scope = deepcopy(original["scope"])
    scope.update(tessera_e4m3_decode_once="1", phases={phase: scope["phases"][phase]}, fixed_launches={phase: []},
                 operators={key: dict(scope["operators"][key], modules=[m], launches={phase: scope["operators"][key]["launches"][phase]})
                            for key, m in zip(labels, modules)})
    ops = list(scope["operators"].values())
    edge = TraceEdge("->".join(modules), 0, 1)
    row, = [r for r in original["boundary_rows"] if r["phase"] == phase and r["edge"] == edge.edge_id
            and [r["left"], r["right"]] == [op["launches"][phase] for op in ops]]
    assert row["price"]["interval_ticks"] == [-2975, -2419] and row["price"]["aa_band_ticks"] == 2614
    checkpoint, = [r for r in original["checkpoint_rows"] if r["phase"] == phase and set(r["active_set"]) == {BF, FP8}]
    assert row["price"]["status"] == checkpoint["price"]["status"] == "hold"
    evidence = {k: original["evidence"][k] for k in ("estimates", "paired_calibration", "resident_tensors")}
    inventory = [b for b in original["resident_inventory"]
                 if any(o["operator"] == labels[0] and o["module"] == modules[0] and o["tensor"].startswith("decoded.")
                        for o in b["owners"])]
    wire = dict(original, scope=scope, site_rows=[], boundary_rows=[row], checkpoint_rows=[checkpoint], evidence=evidence,
                inventory_basis="decoded_copy_only", resident_inventory=inventory)
    opts = []
    for label, module, op in zip(labels, modules, ops):
        members = tuple(f"linear.{role}" for role in op["role_order"])
        fmts = {m: f"{op['family']}_R{q}" for m, q in zip(members, op["reference_rungs"])}
        opts.append(BlockOption(fmts, 1, 100, {phase: "0.01"}, (OperatorUse(label, module, members),), None, (0,), (0,),
                                non_decoded_resident=(100,)))
    case = one_block(tmp_path, wire, opts[0], blocks=tuple((o,) for o in opts), edges={phase: (edge,)})
    unscoped = case.run()
    assert unscoped["status"] == "coverage_error" and not unscoped["points"]
    assert "M=1 requires exactly one attested phase" in unscoped["first_refusal"]
    doc = case.run(objective="workload_ms", workload=WorkloadSpec("step", 1, ((1, 1),)))
    assert doc["mode"] == "cuda_graph" and doc["status"] == "coverage_error" and not doc["points"]
    assert doc["first_refusal"].count("hold") == 2
    assert all(term in doc["first_refusal"] for term in (f"{phase} edge", edge.edge_id, f"{phase} active_set"))


@pytest.mark.parametrize("decode_once,commit,expected", [
    ("unset", _LAYOUT_COMMIT, 1_052_772), ("unset", "4"*40, 100), ("0", "4"*40, 100), ("1", "4"*40, 1_052_772)])
def test_receipt_selects_decoded_bytes_and_preserves_binary64_duration(tmp_path, decode_once, commit, expected):
    wire = receipt_fixture(tmp_path)
    op = op_row(FP8, "x", ("x",), (1024,))
    register(wire, "x", op)
    wire["scope"].update(tessera_e4m3_decode_once=decode_once, tessera_commit=commit)
    if expected == 100:
        wire["resident_inventory"].clear()
    wire["checkpoint_rows"] = [dict(phase=D, active_set=[FP8], price=price(0))]
    option = BlockOption({"x": FP8+"_R1024"}, 0.1, 100, {D: 0.1}, (OperatorUse("x", "x", ("x",)),),
                         None, (0,), (0,), non_decoded_resident=(100,))
    case = one_block(tmp_path, wire, option)
    caps = WorkloadCaps(100, (expected,), None, 0.1)
    doc = case.run(caps=caps)
    point = best(doc)
    assert point["resident_by_rank"] == [expected]
    assert Fraction(point["loss"], doc["loss_scale"]) == Fraction.from_float(0.1)
    assert Fraction(point["workload_ticks"], doc["ticks_per_ms"]) == Fraction.from_float(0.1)
    assert case.run(caps=replace(caps, latency_ms="0.1"))["status"] == "infeasible"


def test_workload_cannot_choose_between_two_attested_contexts_at_the_same_m(tmp_path):
    wire = receipt_fixture(tmp_path)
    register(wire, "a", op_row(BF, "a", ("a",), (1024,)))
    scope = wire["scope"]
    scope["phases"] = PHASES | {"other": PHASES[D] | {"context_length": 4096}}
    scope["operators"]["a"]["launches"]["other"] = scope["operators"]["a"]["launches"][D]
    scope["fixed_launches"]["other"] = []
    option = BlockOption({"a": BF+"_R1024"}, 1, 8, {D: 1}, (OperatorUse("a", "a", ("a",)),), (8,), (0,), (0,))
    case = one_block(tmp_path, wire, option)
    with pytest.raises(CoverageError, match="exactly one attested phase"):
        case.plan(decode_workload())


def test_unpriced_quality_rung_never_enters_the_menu():
    scope, resolver = member_prices(BF, "attn.q", (1024,), (0.125,))
    with pytest.raises(CoverageError, match="rung_not_admitted"):
        BlockOption.from_quality(resolver, scope, BF+"_R1536")


def test_rank_missing_the_requested_rung_still_owns_its_shard(tmp_path):
    wire = receipt_fixture(tmp_path, ranks=2)
    for rank, rung in enumerate((1024, 768)):
        register(wire, str(rank), op_row(BF, "sharded", ("out",), (rung,), rank=rank))
    wire["checkpoint_rows"] = [dict(phase=D, active_set=[BF], price=price(0))]
    option = BlockOption({"out": BF+"_R1024"}, 1, 10, {D: "0.1"}, (OperatorUse("0", "sharded", ("out",)),),
                         (5, 0), (0, 0), (0, 0))
    doc = one_block(tmp_path, wire, option).run(caps=WorkloadCaps(10, (5, 0), None, 1))
    assert (doc["status"], doc["points"]) == ("coverage_error", [])
    assert "missing physical rank owner" in doc["first_refusal"]


def test_multilayer_schedule_binds_repeated_boundary_classes_and_refuses_id_collision(tmp_path):
    """A multi-layer trace repeating shared boundary classes prices every occurrence and replays byte-identically."""
    wire = receipt_fixture(tmp_path)
    # Two layers x two blocks (qkv -> o -> qkv -> o) sharing two boundary classes: qkv->o (2x) and o->qkv (1x).
    for fam, tag in ((BF, "bf16"), (FP8, "fp8")):
        register(wire, f"{tag}/qkv", op_row(fam, "l0.qkv", ("q",), (1024,), alias="qkv/in") | {"modules": ["l0.qkv", "l1.qkv"]})
        register(wire, f"{tag}/o", op_row(fam, "l0.o", ("o",), (1024,), alias="o/in") | {"modules": ["l0.o", "l1.o"]})
    lanes = {tag: wire["scope"]["operators"][f"{tag}/qkv"]["launches"][D] for tag in ("bf16", "fp8")}
    qkv_o_prices = {("bf16", "bf16"): 11, ("fp8", "fp8"): 11, ("bf16", "fp8"): 37, ("fp8", "bf16"): 41}
    o_qkv_prices = {("bf16", "bf16"): 15, ("fp8", "fp8"): 15, ("bf16", "fp8"): 23, ("fp8", "bf16"): 29}
    for (left_tag, right_tag), ticks in qkv_o_prices.items():
        wire["boundary_rows"].append(dict(phase=D, edge="qkv->o", left=lanes[left_tag], right=lanes[right_tag],
                                          price=price(ticks)))
    for (left_tag, right_tag), ticks in o_qkv_prices.items():
        wire["boundary_rows"].append(dict(phase=D, edge="o->qkv", left=lanes[left_tag], right=lanes[right_tag],
                                          price=price(ticks)))
    for active in ([BF], [FP8], [BF, FP8]):
        wire["checkpoint_rows"].append(dict(phase=D, active_set=active, price=price(100)))

    def block_menu(layer_idx, role_key, member_name, *, bf16_loss=10, fp8_loss=1):
        module = f"l{layer_idx}.{role_key}"
        return (
            BlockOption({member_name: BF + "_R1024"}, bf16_loss, 100, {D: "0.001"},
                        (OperatorUse(f"bf16/{role_key}", module, (member_name,)),), None, (0,), (0,),
                        non_decoded_resident=(100,)),
            BlockOption({member_name: FP8 + "_R1024"}, fp8_loss, 100, {D: "0.001"},
                        (OperatorUse(f"fp8/{role_key}", module, (member_name,)),), None, (0,), (0,),
                        non_decoded_resident=(100,)),
        )

    blocks = (
        block_menu(0, "qkv", "l0.q"),
        block_menu(0, "o", "l0.o"),
        block_menu(1, "qkv", "l1.q"),
        block_menu(1, "o", "l1.o"),
    )
    edges = {D: (TraceEdge("qkv->o", 0, 1), TraceEdge("o->qkv", 1, 2), TraceEdge("qkv->o", 2, 3))}
    case = one_block(tmp_path, wire, blocks[0][0], blocks=blocks, edges=edges)
    # Uniform FP8 minimizes loss (4), with 4*1000 isolated + (11 + 15 + 11) edges + 100 checkpoint = 4137 ticks.
    caps = WorkloadCaps(400, (10_000_000,), None, "0.005")
    inputs = case.inputs(caps=caps)
    doc = solve_and_publish_v2(**inputs)
    point = best(doc)
    assert point["loss"] == 4
    assert point["phase_ticks"] == [4137]
    assert [e["edge_id"] for e in point["breakdown"]["edges"]] == ["qkv->o@0:0->1", "o->qkv", "qkv->o@2:2->3"]
    assert [e["ticks"] for e in point["breakdown"]["edges"]] == [11, 15, 11]
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    replayed = replay_pareto_v2(doc, raw, bytes_sha256hex(raw), point_id=point["point_id"], **inputs)
    assert (replayed.point_id, replayed.assignment_sha256) == (point["point_id"], point["assignment_sha256"])

    # Mixed-family optimum: the two qkv->o occurrences bind different lane pairs ((bf16, fp8)=37 vs (fp8, fp8)=11).
    mixed_blocks = (block_menu(0, "qkv", "l0.q", bf16_loss=1, fp8_loss=10), *blocks[1:])
    mixed_schedule = replace(case.schedule, blocks=mixed_blocks)
    mixed_inputs = case.inputs(caps=caps, schedule=mixed_schedule)
    mixed_doc = solve_and_publish_v2(**mixed_inputs)
    mixed_pt = best(mixed_doc)
    assert mixed_pt["loss"] == 4
    assert mixed_pt["phase_ticks"] == [4163]
    assert [e["ticks"] for e in mixed_pt["breakdown"]["edges"]] == [37, 15, 11]
    assert [e["launches"] for e in mixed_pt["breakdown"]["edges"]] == [
        [lanes["bf16"], lanes["fp8"]], [lanes["fp8"], lanes["fp8"]], [lanes["fp8"], lanes["fp8"]],
    ]
    mixed_raw = DIRECT_ASCII_STRICT.encoded(mixed_doc)
    mixed_replay = replay_pareto_v2(mixed_doc, mixed_raw, bytes_sha256hex(mixed_raw),
                                    point_id=mixed_pt["point_id"], **mixed_inputs)
    assert mixed_replay.assignment_sha256 == mixed_pt["assignment_sha256"]
    # Tightening latency to 4150 ticks prices out the 37-tick cross-family edge (4163 > 4150), forcing uniform FP8 (4137).
    tight_pt = best(case.run(caps=replace(caps, latency_ms="0.00415"), schedule=mixed_schedule))
    assert (tight_pt["loss"], tight_pt["phase_ticks"]) == (13, [4137])
    assert [e["ticks"] for e in tight_pt["breakdown"]["edges"]] == [11, 15, 11]

    # Collision guard (both orders): an explicit edge matching a generated disambiguated ID fails closed at pact_exact_v2.
    for edge_name in ("qkv->o@0:0->1", "qkv->o@1:1->2"):
        for left_tag, right_tag in qkv_o_prices:
            wire["boundary_rows"].append(dict(phase=D, edge=edge_name, left=lanes[left_tag], right=lanes[right_tag],
                                              price=price(0)))
    for colliding_edges in (
        (TraceEdge("qkv->o", 0, 1), TraceEdge("qkv->o@0:0->1", 1, 2), TraceEdge("qkv->o", 2, 3)),
        (TraceEdge("qkv->o@1:1->2", 0, 1), TraceEdge("qkv->o", 1, 2), TraceEdge("qkv->o", 2, 3)),
    ):
        refused = case.run(caps=caps, schedule=replace(case.schedule, edges={D: colliding_edges}))
        assert (refused["status"], refused["points"]) == ("coverage_error", [])
        assert "duplicate edge" in refused["first_refusal"]


@pytest.mark.parametrize("receipt_matches", [True, False])
def test_physical_receipt_requires_the_same_activation_operator(tmp_path, receipt_matches):
    from prismaquant.activation_operators import FP8_T2, candidate_format

    wire = receipt_fixture(tmp_path)
    scope = op_row(FP8, "x", ("x",), (1024,))
    if receipt_matches:
        wire["scope"]["tessera_e4m3_decode_once"] = "unset"
        scope["activation_contract"] = FP8_T2
    register(wire, "fp8", scope)
    wire["checkpoint_rows"] = [dict(phase=D, active_set=[FP8], price=price(0))]
    fmt = candidate_format(f"{FP8}_R1024", FP8_T2)
    option = BlockOption({"x": fmt}, 0, 1, {D: 0}, (OperatorUse("fp8", "x", ("x",)),),
                         (1024 * 1028,), (0,), (0,))
    doc = one_block(tmp_path, wire, option).run()
    if receipt_matches:
        assert best(doc)["assignment"] == {"x": fmt}
    else:
        assert doc["status"] == "coverage_error"
        assert "activation_contract mismatch" in doc["first_refusal"]


def test_shared_fp8_alias_separates_t1_and_t2_and_default_scope_round_trips(tmp_path):
    from prismaquant.activation_operators import FP8_T2

    wire = receipt_fixture(tmp_path)
    wire["scope"].update(tessera_e4m3_decode_once="unset", tessera_commit=_LAYOUT_COMMIT)
    t1 = "fp8_per_token_dynamic"
    for key, activation in (("one", t1), ("two", FP8_T2)):
        register(wire, key, op_row(FP8, key, ("proj",), (1024,)) |
                 dict(quantizer="fp8", activation_contract=activation))
    wire["site_rows"] = [dict(phase=D, site="shared", readers=["one", "two"],
                              aliases=["quantized", "quantized"], price=price(0))]
    expected = ComminglingScope.parse(wire["scope"])

    def load():
        source = pin(tmp_path, "activation-receipt", wire)
        return load_commingling_penalties(source.path, expected_sha256=source.sha256, expected_scope=expected)

    with pytest.raises(ValueError, match="quantizer alias crosses activation contracts"):
        load()
    wire["site_rows"][0]["aliases"][1] = "quantized-t2"
    loaded = load()
    assert loaded.scope.operators["one"].activation_contract == t1
    assert loaded.scope.digest() == expected.digest()


@pytest.mark.parametrize("source", ["routed_class_additive_v1", "rate_bracket_v1"])
def test_modeled_whole_operator_refuses_split_reader_sites(source):
    with pytest.raises(CoverageError, match="site effect"):
        BlockOption({},0,0,{},(),(0,),(0,),(0,),sites={D:(("x",("a","b"),("a","b")),)},time_source=source)
