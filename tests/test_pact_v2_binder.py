"""Whole-menu PACT proposals. The largest synthetic menu has 25 fused bindings per lane."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from zipfile import ZipFile

import pytest

from prismaquant.commingling_receipt import COMMINGLING_RECEIPT_SCHEMA, ComminglingScope, load_commingling_penalties
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex, canonical_json_sha256
from prismaquant.fused_tuple_pruner import EnumeratedTupleCandidate, MeasuredTuplePrice, RoleAlternative, compose_enumerated_domain
from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
from prismaquant.joint_projection_contract import REFERENCE_IDENTITY
from prismaquant.measured_runtime_prices import RuntimeBinding
from prismaquant.pact_exact_v2 import CoverageError, Limits, PlacementRule, exact_column, price_assignment
from prismaquant.pact_quality_resolver import QualityScopeKey, ScopedSecondMomentResolver
from prismaquant.pact_v2_binder import (
    BlockOption, OperatorUse, PhysicalSchedule, PinnedFile, TraceEdge, WorkloadCaps, WorkloadSpec,
    bind_commingling_plan, decode_workload, load_workload_spec, prefill_workload, replay_pareto_v2, solve_and_publish_v2,
)
from prismaquant.select_validated_frontier import measured_rows, select_frontier_point

BF, FP8, FP4 = "TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"
D, P = "generation", "prompt"
PHASES = {D: dict(M=1, batch_size=1, context_length=2048), P: dict(M=2048, batch_size=1, context_length=2048)}
RATES = (512, 768, 1024, 1280, 1536)
CELLS = 1024 * 1024
WIDE = WorkloadCaps(3 * CELLS // 2, (10 * CELLS,), None, "1.2")
BLEND = WorkloadSpec("request", 3, ((1, 16), (2048, 1)))
# Each synthetic block takes 1/100 of the eager GB10 uniform schedule time. Its A/A residuals are test inputs.
TIMES = {BF: ("0.06723", "0.52687"), FP8: ("0.07745", "0.22902"), FP4: ("0.06164", "0.35791")}


def pin(root, name, document):
    data = DIRECT_ASCII_STRICT.encoded(document) + b"\n"
    digest = bytes_sha256hex(data)
    path = root / f"{name}-{digest}.json"
    path.write_bytes(data)
    return PinnedFile(path, digest)


def price(ticks, *, hold=False):
    interval = [-6, 6] if hold else [ticks, ticks]
    return dict(estimate_ticks=ticks, interval_ticks=interval, aa_band_ticks=5, evidence="trials", aa_evidence="trials",
                status="hold" if hold else "resolved_nonzero" if ticks else "equivalent_zero",
                admitted_ticks=None if hold else ticks)


def receipt_fixture(root, *, ranks=1):
    source = pin(root, "trials", [0, 1, -1])
    scope = dict(checkpoint_kind="operator_fixture", checkpoint_sha256="1"*64, profile_sha256="2"*64,
                 runtime_image_digest="sha256:"+"3"*64, tessera_commit="4"*40, contract_sha256="5"*64,
                 kernel_build_sha256="6"*64, tessera_serve_mode="resident", tessera_e4m3_decode_once="1",
                 forward_compiled=False, execution_mode="eager", runtime_flags={}, tensor_parallel=ranks,
                 rank_ownership=[f"rank{r}" for r in range(ranks)], structure="dense", phases=PHASES,
                 operators={}, fixed_launches={p: [] for p in PHASES}, routing_trace_sha256=None, routing_histogram={},
                 timing_rule="slowest_rank", protocol_sha256="7"*64, workload_denominator="operator_step",
                 required_fused_strata=[])
    return dict(schema=COMMINGLING_RECEIPT_SCHEMA, scope=scope, ticks_per_ms=1_000_000, fused_models=[],
                evidence={"trials": dict(path=source.path.name, byte_count=source.path.stat().st_size, sha256=source.sha256)},
                site_rows=[], boundary_rows=[], checkpoint_rows=[], inventory_basis="decoded_copy_only", resident_inventory=[])


def op_row(family, module, roles, rungs, *, rank=0, alias="input"):
    return dict(rank=rank, modules=[module], family=family, structure="dense", quantizer=family,
                role_order=roles, role_rows=[1024]*len(roles), columns=1024, reference_rungs=rungs, alias=alias,
                launches={p: [f"{family}/kernel", f"{p}/decoder"] for p in PHASES})


def census_row(rank, backing, size, owners):
    return dict(rank=rank, backing=backing, byte_count=size,
                owners=[dict(operator=k, module=m, tensor=t) for k, m, t in owners], evidence="trials")


def register(receipt, key, op):
    receipt["scope"]["operators"][key] = op
    if op["family"] == FP8:
        rows = sum(op["role_rows"])
        for m in op["modules"]:
            for tensor, size in (("decoded.weight", rows*op["columns"]), ("decoded.scale", 4*rows)):
                receipt["resident_inventory"].append(census_row(op["rank"], f"{key}/{m}/{tensor}", size, [(key, m, tensor)]))


@dataclass
class Case:
    root: Path
    wire: dict
    schedule: PhysicalSchedule

    def inputs(self, *, wire=None, schedule=None, **overrides):
        wire = self.wire if wire is None else wire
        return dict(receipt=pin(self.root, "receipt", wire), expected_scope=wire["scope"],
                    schedule=pin(self.root, "menu", asdict(schedule or self.schedule)), workload=decode_workload(),
                    caps=WIDE, objective="decode_ms") | overrides

    def run(self, **kwargs):
        return solve_and_publish_v2(**self.inputs(**kwargs))

    def plan(self, spec):
        src = pin(self.root, "receipt", self.wire)
        prices = load_commingling_penalties(src.path, expected_sha256=src.sha256, expected_scope=self.wire["scope"])
        return bind_commingling_plan(prices, self.schedule, spec)


def member_prices(family, member, rungs, errors):
    weights = {"shape": [2, 2], "dtype": "torch.float32", "logical_bytes": 16}
    teacher = {"config": {}, "weight_map": {}, "shards": [{"sha256": "b" * 64}]}
    arithmetic = {"aggregation": "sum_signed_invocations_then_square",
                  "projection_backend": REFERENCE_IDENTITY, "projection_dtype": "torch.float32",
                  "delta_dtype": "torch.float32"}
    probe = {"schema": "prismaquant.joint_aura.probes.v2", "seed_base": 42, "n_probes": 2,
             "source_model": {**teacher, "schema": "prismaquant.streamed_model.identity.v1",
                              "content_sha256": canonical_json_sha256(teacher, where="test teacher")},
             "temperature": 1.0, "calibration_sha256": "c" * 64, "producer_source_sha256": "d" * 64,
             "calibration_shape": [1, 4], "token_scope": "all", "distribution": "rademacher",
             "normalization": "global_kl_fisher", "arithmetic": arithmetic}
    probe_sha = joint_identity_sha256(probe)
    rows = {}
    for rung, error in zip(rungs, errors, strict=True):
        operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": member, "format": f"{family}_R{rung}",
                    "source_weight": {**weights, "content_sha256": "a" * 64},
                    "rendered_weight": {**weights, "content_sha256": f"{rung:064x}"},
                    "activation": {"schema": "prismaquant.joint_aura.activation.v1",
                                   "quantizes_input": family != "TESSERA_BF16_K1",
                                   "activation_max_abs": 2.0, "input_global_scale": 1.0},
                    "arithmetic": arithmetic, "probe_identity_sha256": probe_sha}
        components = [dict(activation=0.0, weight=float(w) - 0.5, mixed=0.5, total=float(w)) for w in (error, 0)]
        rows[rung] = make_joint_aura_entry(operator_identity=operator, probe_identity=probe, signed_components=components)
    context = dict(family=family, served_structure="dense", served_recipe="physical fixture", layout="tight")
    scope = QualityScopeKey.from_validated_row(rows[rungs[0]], **context)
    return scope, ScopedSecondMomentResolver(scope, rows, anchor_contexts=dict.fromkeys(rungs, context), admitted_rungs=rungs)


@pytest.fixture
def menu(tmp_path):
    wire = receipt_fixture(tmp_path)
    fused, single = [], []
    extensions = 0
    members = ("attn.q", "attn.k", "attn.out")
    errors = ((32, 16, 8, 4, 2), (2, 3, 4, 5, 6), (16, 8, 4, 3, 2))
    for family, multiplier in ((BF, 1), (FP8, 2), (FP4, 5)):
        rates = (896,) if family == FP4 else RATES
        resolved = {}
        family_ms = dict(zip(PHASES, TIMES[family]))
        for member, curve in zip(members, errors):
            scope, resolver = member_prices(family, member, rates, [n * multiplier / 512 for n in curve[:len(rates)]])
            for q in rates:
                fmt = f"{family}_R{q}"
                resolved[member, q] = resolver.resolve(member, fmt, scope)
                if member == members[-1]:
                    key = f"{family}/out/{q}"
                    register(wire, key, op_row(family, member, ("out",), (q,)))
                    size = CELLS * q // 2048
                    single.append(BlockOption.from_quality(resolver, scope, fmt, wire_bytes=size, phase_ms=family_ms,
                                  operators=(OperatorUse(key, member, (member,)),), resident_bytes=None, non_decoded_resident=(size,),
                                  scratch_peak=(0,), activation_peak=(0,)))

        losses, scale = exact_column(v.row["predicted_dloss"] for v in resolved.values())
        loss = dict(zip(resolved, losses))
        decoded = {BF: 0, FP4: 0, FP8: CELLS + 4096}[family]
        roles = {m: [RoleAlternative(m, f"{family}_R{q}", q, loss[m, q], CELLS*q//2048, (CELLS*q//2048 + decoded,),
                                     (0, 0), (), True) for q in rates] for m in members[:2]}
        bindings, uses = [], {}
        time, ms_scale = exact_column(TIMES[family])
        for qs in product(rates, repeat=2):
            fmts = {m: f"{family}_R{q}" for m, q in zip(roles, qs)}
            key = f"{family}/qk/{qs[0]}-{qs[1]}"
            register(wire, key, op_row(family, "attn.qk", ("q", "k"), qs))
            uses[tuple(sorted(fmts.items()))] = (OperatorUse(key, "attn.qk", tuple(roles)),)
            ids = {m: resolved[m, q].row["joint_operator_identity_sha256"] for m, q in zip(roles, qs)}
            binding = RuntimeBinding(fmts, ids, dict.fromkeys(roles, (1024, 1024)), "TSRFUSE1 per_member")
            size = CELLS * sum(qs) // 2048
            bindings.append(MeasuredTuplePrice(binding, size, (size + 2 * decoded,), time))
        result = compose_enumerated_domain("attn.qk", roles, bindings, phases=tuple(PHASES))
        assert result.status == "complete"
        extensions += result.attempted_extensions
        fused.extend(BlockOption.from_fused(c, phases=tuple(PHASES), loss_scale=scale, ticks_per_ms=ms_scale,
                     operators=uses[c.assignment], scratch_peak=(0,), activation_peak=(0,)) for c in result.tuples)
    families = tuple(TIMES)
    edge = TraceEdge("attn.qk->attn.out", 0, 1)
    for p in PHASES:
        for left, right in product(families, repeat=2):
            wire["boundary_rows"].append(dict(phase=p, edge=edge.edge_id, left=[f"{left}/kernel", f"{p}/decoder"],
                                             right=[f"{right}/kernel", f"{p}/decoder"], price=price(0)))
        for size in (1, 2):
            for active in combinations(families, size):
                wire["checkpoint_rows"].append(dict(phase=p, active_set=active, price=price(20_000 if size == 2 else 0)))
    return Case(tmp_path, wire, PhysicalSchedule(ComminglingScope.parse(wire["scope"]).digest(), "quantizable_wire",
                (tuple(fused), tuple(single)), dict.fromkeys(PHASES, (edge,)), 0, (0,), PlacementRule((0,)),
                tuple_extensions=extensions))


def best(doc):
    assert doc["status"] == "complete" and doc["complete"] and doc["selection_status"] == "proposal"
    point, = doc["points"]
    assert point["point_id"] == doc["selected_point_id"]
    return point


def family_set(point):
    return {fmt.rsplit("_R", 1)[0] for fmt in point["assignment"].values()}


# Two BF16 blocks take (16 * 2 * .06723 + 2 * .52687) / 3 ms per request.
CROSSING = Fraction(3_205_100, 3_000_000)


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
    measured = dict(doc["points"][0], path="measured", kl=0.01, bpp=4.0, whole_artifact_upper_bound_bytes=100)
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


def one_block(root, wire, option, **schedule_args):
    ranks = wire["scope"]["tensor_parallel"]
    schedule = PhysicalSchedule(ComminglingScope.parse(wire["scope"]).digest(), "quantizable_wire", ((option,),),
                                dict.fromkeys(wire["scope"]["phases"], ()), 0, (0,)*ranks, PlacementRule((0,)*ranks))
    return Case(root, wire, replace(schedule, **schedule_args))


@pytest.mark.parametrize("objective,shorthand,m", [("decode_ms", decode_workload, 16), ("prefill_ms", prefill_workload, 1024)])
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
    assert case.run(caps=replace(cap, placement=(29,)))["status"] == "infeasible"
    wire["site_rows"][0]["price"] = price(0, hold=True)
    refused = case.run(caps=replace(cap, wire=0))
    assert refused["status"] == "coverage_error" and refused["points"] == []
    assert f"{D} site" in refused["first_refusal"] and "hold" in refused["first_refusal"]
    measured = replace(option, time_source="measured_whole_tuple", sites={}, phase_ms={D: Fraction(999_943, 3_000_000)})
    whole = best(case.run(caps=cap, schedule=replace(case.schedule, blocks=((measured,),))))
    assert whole["phase_ticks"] == point["phase_ticks"] and whole["breakdown"]["blocks"][0]["site_ticks"] == [{}]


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
    doc = case.run()
    assert doc["mode"] == "cuda_graph" and doc["status"] == "coverage_error" and not doc["points"]
    assert doc["first_refusal"].count("hold") == 2
    assert all(term in doc["first_refusal"] for term in (f"{phase} edge", edge.edge_id, f"{phase} active_set"))


@pytest.mark.parametrize("decode_once,expected", [("unset", 1_052_772), ("0", 100), ("1", 1_052_772)])
def test_receipt_selects_decoded_bytes_and_preserves_binary64_duration(tmp_path, decode_once, expected):
    wire = receipt_fixture(tmp_path)
    op = op_row(FP8, "x", ("x",), (1024,))
    register(wire, "x", op)
    wire["scope"]["tessera_e4m3_decode_once"] = decode_once
    if decode_once == "0":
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
