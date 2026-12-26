"""CPU fixtures use at most four blocks, two formats, two phases and two ranks on one worker."""
import json
import subprocess
import sys
from dataclasses import asdict, replace
from decimal import Decimal
from fractions import Fraction
from itertools import product
from random import Random

import pytest

from prismaquant.activation_operators import NVFP4_T2, candidate_format
from prismaquant.commingling_receipt import _LAYOUT_COMMIT, ComminglingScope, load_commingling_penalties
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from prismaquant.pact_v2_binder import (
    OperatorUse, PhysicalSchedule, PinnedFile, WorkloadCaps, WorkloadSpec, decode_workload, replay_pareto_v2,
    solve_and_publish_v2,
)
from prismaquant.pact_v2_schedule_builder import (
    BlockTopology, EdgeTopology, ModelTopology, assemble_commingling_receipt, build_physical_schedule,
    build_sequential_topology, write_physical_schedule,
)
from tests.pact_v2_fixtures import BF, D, FP4, FP8, PHASES, op_row, pin, receipt_fixture

A, B, C = BF + "_R1024", FP4 + "_R896", BF + "_R832"
CANDIDATES = (("a", A), ("b", B))
FIXED_FRAME = ("adapter", A)


def observation(mean, **changes):
    return dict(mean_ms=mean, ci95_ms=[mean, mean], matched_aa_q95_ms="0.01",
                evidence="trials", aa_evidence="trials") | changes


def case(root, *, hybrid=False, ranks=1, block_menus=None, candidate_formats=CANDIDATES):
    def block(layer, suffix, *members):
        return BlockTopology(layer, suffix, f"{layer}.{suffix}", members, "input", suffix)

    if hybrid:
        split = replace(block(1, "shared", "s"), additional_readers=(OperatorUse("routed", "1.bank", ("r",)),),
                        sites={p: (("branch", ("shared", "routed"), ("q", "q")),) for p in PHASES})
        layers = [[block(0, "conv", "c")], [block(1, "attn", "q", "k"), split]]
        a_members = {"q", "k"}
    else:
        layers = [[block(i, "pair", f"q{i}", f"k{i}"), block(i, "out", f"o{i}")] for i in range(2)]
        a_members = {"q0", "k0"}
    topology = build_sequential_topology(layers, lambda l, r: f"{l.group_name}/{r.group_name}",
                                         fixed_wire=5, fixed_resident=(13,) * ranks, fixed_wire_manifest={"adapter": A})
    if block_menus is not None:
        topology = replace(topology, blocks=tuple(replace(b, candidate_formats=menu)
                                                  for b, menu in zip(topology.blocks, block_menus, strict=True)))

    def candidates(block):
        return candidate_formats if block.candidate_formats is None else block.candidate_formats

    template = receipt_fixture(root, ranks=ranks)
    scope, evidence = template["scope"], template["evidence"]
    scope["operators"]["output"] = op_row("stock", "lm_head", ("logits",), (1024,))
    if hybrid:
        scope.update(structure="routed_moe", routing_trace_sha256="a"*64, routing_histogram={"bank": 3})
    losses, wire, isolated, backings, shared = {}, {FIXED_FRAME: 5}, {}, [], [[] for _ in range(ranks)]
    for rank in range(ranks):
        fixed = f"fixed{rank}"
        scope["operators"][fixed] = op_row(BF, "adapter", ("proj",), (1024,), rank=rank)
        shared[rank].append(dict(module="adapter", operator=fixed, tensor="table"))
        for group in topology.blocks:
            for reader in group.readers:
                for tag, fmt in candidates(group):
                    key = f"{tag}/{reader.operator}" if rank == 0 else f"{rank}/{tag}/{reader.operator}"
                    roles = tuple(f"role{i}" for i in range(len(reader.members)))
                    family, rung = fmt.rsplit("_R", 1)
                    op = op_row(family, reader.module, roles, (int(rung),)*len(roles), rank=rank)
                    structure = "routed_moe" if reader.module == "1.bank" else "dense"
                    scope["operators"].setdefault(key, op | dict(modules=[], structure=structure))["modules"].append(reader.module)
                    for member in reader.members:
                        losses.setdefault(member, {})[fmt] = "0.2" if (member in a_members) == (fmt == A) else "1.8"
                    wire[reader.module, fmt] = 20 if fmt == A else 12
                    for p in PHASES:
                        isolated[p, key] = 1 if fmt == A else 2
                    owner = dict(module=reader.module, operator=key, tensor="weight")
                    backings.append(dict(rank=rank, backing=f"{key}/{reader.module}", owners=[owner],
                                         byte_count=(30 if fmt == A else 18) + rank))
                    shared[rank].append(owner | {"tensor": "table"})
        backings.append(dict(rank=rank, backing="common", byte_count=7, owners=shared[rank]))
    census = pin(root, "census", dict(scope_sha256=ComminglingScope.parse(scope).digest(),
                 modules={k: op["modules"] for k, op in scope["operators"].items()}, backings=backings))
    evidence["resident_tensors"] = dict(path=census.path.name, byte_count=census.path.stat().st_size, sha256=census.sha256)
    boundaries, checkpoints, sites = [], [], []
    for p in PHASES:
        for edge_id in sorted({e.edge_id for e in topology.edges}):
            for left, right in product((BF, FP4), repeat=2):
                boundaries.append(dict(phase=p, edge=edge_id, left=[left+"/kernel", p+"/decoder"],
                    right=[right+"/kernel", p+"/decoder"], observation=observation("0.03" if left == right else "0.07")))
        for families in ([BF], [FP4], [FP4, BF]):
            fit = observation("-0.02")
            if len(families) > 1:
                fit["held_out"] = dict(mean_ms=0, ci95_ms=["-0.01", "0.01"], matched_aa_q95_ms="0.01")
            checkpoints.append(dict(phase=p, active_set=families, observation=fit))
        if hybrid:
            for rank, (tag, _) in product(range(ranks), candidates(topology.blocks[-1])):
                prefix = f"{rank}/{tag}" if rank else tag
                sites.append(dict(phase=p, site="branch", readers=[f"{prefix}/shared", f"{prefix}/routed"],
                                  aliases=["q", "q"], observation=observation("-0.04")))
    receipt_args = dict(scope=scope, ticks_per_ms=100, evidence=evidence, inventory_basis="resident_tensors",
                        resident_inventory=[r | {"evidence": "resident_tensors"} for r in backings],
                        boundary_rows=boundaries, site_rows=sites, checkpoint_rows=checkpoints)
    schedule_args = dict(topology=topology, b2_losses=losses, wire_bytes=wire, isolated_phase_ms=isolated,
                         candidate_formats=candidate_formats, byte_scope="tsrfuse1_served_window_frame_bytes")
    return receipt_args, schedule_args


def hybrid_case(root, *, disjoint=False, inherit=False):
    dense = (("d", C),) if disjoint else (("d", C), ("a", A))
    routed = (("b", B),) if disjoint else (("b", B), ("r", A))
    return case(root, hybrid=True, block_menus=(None if inherit else dense, dense, routed),
                candidate_formats=dense if inherit else None)


def open_receipt(root, args):
    built = assemble_commingling_receipt(**args)
    source = PinnedFile(root / "receipt.json", built.sha256)
    source.path.write_bytes(built.raw_bytes)
    receipt = load_commingling_penalties(source.path, expected_sha256=source.sha256, expected_scope=args["scope"])
    return source, receipt


def decode_batch_solve_inputs(root):
    raw = receipt_fixture(root)
    scope = raw["scope"]
    scope["phases"] = {f"B{batch}": dict(M=batch, batch_size=batch, context_length=2048) for batch in (1, 4, 8)}
    scope["fixed_launches"] = {phase: [] for phase in scope["phases"]}
    fast = candidate_format(B, NVFP4_T2)
    options = (("bf16", A), ("native", fast))
    isolated = {}
    for (tag, fmt), family, times in zip(options, (BF, FP4), (("1.3", "2.6", "5.2"), (1, 2, 4)), strict=True):
        key = f"{tag}/proj"
        op = op_row(family, "proj", ("proj",), (1024 if fmt == A else 896,))
        if fmt == fast:
            op["activation_contract"] = NVFP4_T2
        op["launches"] = {phase: [f"{tag}/kernel", f"{phase}/decoder"] for phase in scope["phases"]}
        scope["operators"][key] = op
        raw["checkpoint_rows"].extend(dict(phase=phase, active_set=[family], observation=observation(0))
                                      for phase in scope["phases"])
        isolated.update(((phase, key), ms) for phase, ms in zip(scope["phases"], times, strict=True))
    raw.pop("schema")
    raw.pop("fused_models")
    raw["ticks_per_ms"] = 100
    source, receipt = open_receipt(root, raw)
    topology = ModelTopology((BlockTopology(0, "proj", "proj", ("weight",), "input", "proj"),), ())
    built = build_physical_schedule(topology, receipt, {"weight": {A: 199, fast: 200}},
                                    {("proj", A): 20, ("proj", fast): 12}, isolated,
                                    resident_bytes={("proj", A): (40,), ("proj", fast): (24,)},
                                    candidate_formats=options, byte_scope="fixture frame bytes")
    return dict(receipt=source, expected_scope=scope,
                schedule=write_physical_schedule(built, root / "schedule.json"),
                workload=WorkloadSpec("step", 4, ((1, 2), (4, 3), (8, 1)), decode_only=True),
                caps=WorkloadCaps(20, (40,), None, 6), objective="workload_ms")


def test_decode_batch_weights_select_and_replay_the_native_lane(tmp_path):
    inputs = decode_batch_solve_inputs(tmp_path)
    pure = solve_and_publish_v2(**inputs)
    assert pure["workload"]["decode_only"] is True
    (slow,) = pure["points"]
    assert slow["assignment"] == {"weight": A} and slow["loss"] == 199
    assert Fraction(slow["workload_ticks"], pure["ticks_per_ms"]) == Fraction("3.9")

    policy = dict(goal="frontier", max_loss_rel="1/199")
    selected = solve_and_publish_v2(**inputs, **policy)
    fast = next(p for p in selected["points"] if p["point_id"] == selected["selected_point_id"])
    assert fast["assignment"] == {"weight": candidate_format(B, NVFP4_T2)}
    assert [Fraction(t, selected["ticks_per_ms"]) for t in fast["phase_ticks"]] == [1, 2, 4]
    assert Fraction(fast["workload_ticks"], selected["ticks_per_ms"]) == 3
    assert selected["latency_selection"] == dict(
        rule="min_workload_ticks_within_relative_loss", max_loss_rel="1/199", selected_point_id=fast["point_id"],
        pure_loss_point_id=slow["point_id"], delta_loss=1, delta_wire_bytes=-8, delta_workload_ticks=-360,
    )
    assert solve_and_publish_v2(**inputs, goal="frontier", max_loss_rel="0.005")["selected_point_id"] == slow["point_id"]
    raw = DIRECT_ASCII_STRICT.encoded(selected)
    digest = bytes_sha256hex(raw)
    check = replay_pareto_v2(selected, raw, digest, point_id=fast["point_id"], **inputs, **policy)
    assert (check.frontier_sha256, check.assignment_sha256) == (digest, fast["assignment_sha256"])
    with pytest.raises(ValueError, match="frontier replay differs"):
        replay_pareto_v2(selected, raw, digest, point_id=fast["point_id"], **inputs, goal="frontier", max_loss_rel=0)


@pytest.mark.parametrize(("invalid_ms", "reason"), [(None, "missing isolated"), (0, "positive active phase")])
def test_latency_selection_refuses_unpriced_decode_batch(tmp_path, invalid_ms, reason):
    inputs = decode_batch_solve_inputs(tmp_path)
    schedule = inputs["schedule"].read_json()
    timing = schedule["blocks"][0][1]["phase_ms"]
    if invalid_ms is None:
        del timing["B8"]
    else:
        timing["B8"] = invalid_ms
    result = solve_and_publish_v2(**(inputs | {"schedule": pin(tmp_path, "invalid", schedule)}),
                                  goal="frontier", max_loss_rel="1/199")
    assert (result["status"], result["selected_point_id"], result["points"]) == ("coverage_error", None, [])
    assert reason in result["first_refusal"]


@pytest.mark.parametrize("hybrid,ranks", [(False, 1), (False, 2), (True, 1), (True, 2)])
def test_physical_trace_solves_and_replays(tmp_path, hybrid, ranks):
    observations, tables = case(tmp_path, hybrid=hybrid, ranks=ranks)
    receipt_pin, receipt = open_receipt(tmp_path, observations)
    rng = Random(5576)
    for key in ("site_rows", "boundary_rows", "checkpoint_rows", "resident_inventory"):
        rng.shuffle(observations[key])
    assert assemble_commingling_receipt(**observations).raw_bytes == receipt_pin.path.read_bytes()
    built = build_physical_schedule(receipt=receipt, **tables)
    # Captured from 5217abeb62 with the dense TP1 and hybrid TP2 inputs.
    uniform_digests = {
        (False, 1): ("558d60769932dd5d9ece483c8a65f337d2df95b704030e9719eb2ab938584194",
                     "d2c1a3aba1339ced1fafd7c3a9cef30020d6e2c55ae48d41530447636c70e3fd"),
        (True, 2): ("2ce77644e4a89636f768a65a29685b800928e794322b2b3e4237c27822574922",
                    "ac2b00a78ed53c64b53350b2e0c5e9b431c51023e2ab70246ec2f8bf935e4039"),
    }
    if (hybrid, ranks) in uniform_digests:
        assert (receipt_pin.sha256, built.sha256) == uniform_digests[hybrid, ranks]
    entries = list(tables["wire_bytes"].items())
    rng.shuffle(entries)
    assert build_physical_schedule(receipt=receipt, **(tables | {"wire_bytes": dict(entries)})).raw_bytes == built.raw_bytes
    declared = {cell: tuple((37 if cell[1] == A else 25) + rank for rank in range(ranks))
                for cell in tables["wire_bytes"] if cell != FIXED_FRAME}
    assert build_physical_schedule(receipt=receipt, resident_bytes=declared, **tables).raw_bytes == built.raw_bytes
    schedule = write_physical_schedule(built, tmp_path / "new" / "schedule.json")
    assert schedule.sha256 == bytes_sha256hex(schedule.path.read_bytes()) == DIRECT_ASCII_STRICT.sha256(built.schedule)
    physical = PhysicalSchedule.read(schedule)
    assert physical.scope_digest == ComminglingScope.parse(observations["scope"]).digest()
    args = dict(schedule=schedule, receipt=receipt_pin, expected_scope=observations["scope"], workload=decode_workload(),
                caps=WorkloadCaps(85, None, None, 10), objective="decode_ms")
    doc = solve_and_publish_v2(**args)
    assert doc["status"] == "complete", doc["first_refusal"]
    point, = doc["points"]
    if hybrid:
        assignment = dict(c=B, q=A, k=A, s=B, r=B)
        readers = [labels for _, labels, _ in physical.blocks[-1][1].sites[D]]
        assert readers == [("b/shared", "b/routed"), ("1/b/shared", "1/b/routed")][:ranks]
        assert point["breakdown"]["blocks"][-1]["site_ticks"] == [{"branch": -4}]
        assert point["phase_ticks"] == [708]
    else:
        assignment = dict(q0=A, k0=A, o0=B, q1=B, k1=B, o1=B)
        edges = point["breakdown"]["edges"]
        assert [e["edge_id"] for e in edges] == ["pair/out@0:0->1", "out/pair", "pair/out@2:2->3"]
        assert [e["ticks"] for e in edges] == [7, 3, 3]
        assert point["phase_ticks"] == [711]
    assert point["assignment"] == assignment
    assert Fraction(point["loss"], doc["loss_scale"]) == Fraction(len(assignment), 5)
    assert point["wire_bytes"] == 61 and point["resident_by_rank"] == [97, 101][:ranks]
    assert tuple(built.uniform_reference_stats) == (A, B)
    uniform = built.uniform_reference_stats[B]
    assert uniform["wire_bytes"] == 53 and uniform["resident_by_rank"] == [85, 89][:ranks]
    assert uniform["isolated_ms"] == dict.fromkeys(PHASES, "8")
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    replay = replay_pareto_v2(doc, raw, bytes_sha256hex(raw), point_id=point["point_id"], **args)
    assert replay.assignment_sha256 == DIRECT_ASCII_STRICT.sha256(assignment)
    if hybrid and ranks == 2:
        rows = observations["site_rows"]
        rows.remove(next(r for r in rows if r["phase"] == D and r["readers"] == ["1/b/shared", "1/b/routed"]))
        partial, _ = open_receipt(tmp_path, observations)
        refused = solve_and_publish_v2(**(args | {"receipt": partial}))
        assert refused["status"] == "coverage_error" and "1/b/routed" in refused["first_refusal"]


@pytest.mark.parametrize("disjoint", [False, True])
def test_heterogeneous_block_menus_solve_and_replay(tmp_path, disjoint):
    observations, tables = hybrid_case(tmp_path, disjoint=disjoint)
    source, receipt = open_receipt(tmp_path, observations)
    del tables["candidate_formats"]
    built = build_physical_schedule(receipt=receipt, **tables)
    assert build_physical_schedule(receipt=receipt, candidate_formats=(), **tables).raw_bytes == built.raw_bytes
    schedule = write_physical_schedule(built, tmp_path / "schedule.json")
    conv, attn, moe = PhysicalSchedule.read(schedule).blocks
    assert [o.assignment["c"] for o in conv] == ([C] if disjoint else [C, A])
    assert [o.assignment["q"] for o in attn] == ([C] if disjoint else [C, A])
    assert [o.assignment["r"] for o in moe] == ([B] if disjoint else [B, A])
    if disjoint:
        assert built.uniform_reference_stats == {}
    else:
        assert attn[1].operators[0].operator == "a/attn"
        assert [u.operator for u in moe[1].operators] == ["r/shared", "r/routed"]
        assert built.uniform_reference_stats == {A: dict(wire_bytes=85, resident_bytes=133, resident_by_rank=[133],
                                                         loss_b2="29/5", isolated_ms=dict.fromkeys(PHASES, "4"))}

    args = dict(schedule=schedule, receipt=source, expected_scope=observations["scope"], workload=decode_workload(),
                caps=WorkloadCaps(61, None, None, 10), objective="decode_ms")
    doc = solve_and_publish_v2(**args)
    assert doc["status"] == "complete", doc["first_refusal"]
    point, = doc["points"]
    assignment = dict(c=C, q=C if disjoint else A, k=C if disjoint else A, s=B, r=B)
    assert point["assignment"] == assignment
    assert Fraction(point["loss"], doc["loss_scale"]) == (Fraction(21, 5) if disjoint else 1)
    assert point["wire_bytes"] == (53 if disjoint else 61)
    assert point["resident_by_rank"] == ([85] if disjoint else [97])
    assert point["phase_ticks"] == ([804] if disjoint else [704])
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    digest = bytes_sha256hex(raw)
    replay = replay_pareto_v2(doc, raw, digest, point_id=point["point_id"], **args)
    assert (replay.point_id, replay.assignment_sha256, replay.frontier_sha256) == (
        point["point_id"], DIRECT_ASCII_STRICT.sha256(assignment), digest)
    conflict = pin(tmp_path, "conflict", built.schedule | {"wire_health_escapes": {"c": {C: "lost"}}})
    refused = solve_and_publish_v2(**(args | dict(schedule=conflict)))
    assert refused["status"] == "coverage_error" and "failed wire_health" in refused["first_refusal"]


def test_heterogeneous_block_menus_refuse_invalid_candidates_and_prices(tmp_path):
    observations, tables = hybrid_case(tmp_path)
    _, receipt = open_receipt(tmp_path, observations)
    topology, losses, wire = (tables[k] for k in ("topology", "b2_losses", "wire_bytes"))
    resident = {cell: (37 if cell[1] == A else 25,) for cell in wire if cell != FIXED_FRAME}
    assert build_physical_schedule(receipt=receipt, resident_bytes=resident, **tables).raw_bytes == (
        build_physical_schedule(receipt=receipt, **tables).raw_bytes)
    dense_only, stray_module, stray_member = ("0.conv", C), ("1.bank", C), "r"
    for menu, message in [
        ([], "empty or missing"), (None, "empty or missing"),
        ((("x", A), ("y", A)), "duplicate candidates"),
        ((("x", A), ("x", C)), "duplicate candidates"),
        ((("x", "BF16"),), "invalid Tessera format"),
    ]:
        blocks = (replace(topology.blocks[0], candidate_formats=menu), *topology.blocks[1:])
        with pytest.raises(ValueError, match=message):
            build_physical_schedule(receipt=receipt, **(tables | {"topology": replace(topology, blocks=blocks)}))
    for changes, message in [
        (dict(wire_bytes=wire | {stray_module: 10}), "wire bytes outside"),
        (dict(resident_bytes=resident | {stray_module: (10,)}), "resident bytes outside"),
        (dict(b2_losses=losses | {stray_member: losses[stray_member] | {C: 1}}), "B2 loss for 'r' outside"),
        (dict(wire_bytes={k: v for k, v in wire.items() if k != dense_only}), "missing wire bytes"),
        (dict(resident_bytes={k: v for k, v in resident.items() if k != dense_only}), "missing resident bytes"),
        (dict(b2_losses=losses | {"c": {A: 1}}), "missing B2 loss for c"),
    ]:
        with pytest.raises(ValueError, match=message):
            build_physical_schedule(receipt=receipt, **(tables | changes))


def test_topology_parses_optional_candidate_pairs_from_json():
    block = asdict(BlockTopology(0, "g", "m", ("w",), "input", "op"))
    for raw, expected in [(None, None), ([["a", A]], (("a", A),))]:
        topology = ModelTopology.from_json(dict(blocks=[block | {"candidate_formats": raw}], edges=[]))
        assert topology.blocks[0].candidate_formats == expected
    for raw, message in [
        ({"a": A}, "must be a sequence"), (["ab"], "must be .* pairs"),
        ([["a", A, B]], "must be .* pairs"), ([[42, A]], "candidate prefix must be a non-empty string"),
        ([["a", 42]], "candidate format must be a non-empty string"),
    ]:
        with pytest.raises(ValueError, match=message):
            ModelTopology.from_json(dict(blocks=[block | {"candidate_formats": raw}], edges=[]))


@pytest.mark.parametrize("held_out", ["absent", "null", "outside_band"])
def test_mixed_checkpoint_requires_held_out_equivalence(tmp_path, held_out):
    observations, tables = case(tmp_path)
    row = next(r for r in observations["checkpoint_rows"] if r["phase"] == D and len(r["active_set"]) == 2)
    summary = dict(mean_ms="0.0101", ci95_ms=["-0.0101", "0.0101"], matched_aa_q95_ms="0.0101")
    row["observation"]["held_out"] = summary
    _, admitted = open_receipt(tmp_path, observations)
    key = frozenset((BF, FP4))
    assert next(r.price for r in admitted.checkpoint_rows if (r.phase, r.key) == (D, key)).admitted_ticks == -2
    if held_out == "absent":
        del row["observation"]["held_out"]
    elif held_out == "null":
        row["observation"]["held_out"] = None
    else:
        summary["ci95_ms"][1] = "0.0102"
    source, receipt = open_receipt(tmp_path, observations)
    held = next(r.price for r in receipt.checkpoint_rows if (r.phase, r.key) == (D, key))
    assert (held.status, held.interval_ticks, held.admitted_ticks) == ("hold", None, None)
    built = build_physical_schedule(receipt=receipt, **tables)
    doc = solve_and_publish_v2(schedule=write_physical_schedule(built, tmp_path / "schedule.json"), receipt=source,
        expected_scope=observations["scope"], workload=decode_workload(), caps=WorkloadCaps(85, None, None, 10), objective="decode_ms")
    assert (doc["status"], doc["complete"], doc["points"]) == ("coverage_error", False, [])
    assert "active_set" in doc["first_refusal"] and "hold" in doc["first_refusal"]


def test_measured_intervals_round_outward_and_keep_signed_prices(tmp_path):
    args, _ = case(tmp_path)
    first, second, third = args["boundary_rows"][:3]
    first["observation"] = observation("0.005", ci95_ms=["-0.01", "0.01"])
    second["observation"] = observation("-0.025", ci95_ms=["-0.026", "-0.024"])
    third["observation"] = observation("0.015", ci95_ms=["0.01", "0.02"])
    _, receipt = open_receipt(tmp_path, args)
    rows = {(r.phase, r.edge, r.left, r.right): r.price for r in receipt.boundary_rows}
    for row, expected in [(first, ("equivalent_zero", (-1, 1), 0)), (second, ("resolved_nonzero", (-3, -2), -2)),
                          (third, ("hold", (1, 2), None))]:
        price = rows[row["phase"], row["edge"], tuple(row["left"]), tuple(row["right"])]
        assert (price.status, price.interval_ticks, price.admitted_ticks) == expected


@pytest.mark.parametrize("mean,ci,band,bounds", [("0.0101", ["0.0100", "0.0102"], "0.0101", (1, 2)),
                                                 ("-0.0101", ["-0.0102", "-0.0100"], "0.0101", (-2, -1)),
                                                 ("0.0199", ["0.0198", "0.0200"], "0.0199", (1, 2))])
def test_subtick_overlap_stays_on_hold(tmp_path, mean, ci, band, bounds):
    args, _ = case(tmp_path)
    args["boundary_rows"] = args["boundary_rows"][:1]
    args["boundary_rows"][0]["observation"] = observation(mean, ci95_ms=ci, matched_aa_q95_ms=band)
    _, receipt = open_receipt(tmp_path, args)
    price = receipt.boundary_rows[0].price
    assert (price.status, price.admitted_ticks, price.interval_ticks, price.aa_band_ticks) == ("hold", None, bounds, 1)


def test_full_census_refuses_a_backing_from_other_pinned_evidence(tmp_path):
    args, _ = case(tmp_path)
    args["resident_inventory"][0]["evidence"] = "trials"
    with pytest.raises(ValueError, match="resident_tensors evidence"):
        assemble_commingling_receipt(**args)


@pytest.mark.parametrize("state,commit,decoded", [
    ("unset", _LAYOUT_COMMIT, 12), ("unset", "4"*40, 0), ("0", "4"*40, 0), ("1", "4"*40, 12)])
def test_three_states_bind_selected_and_fixed_decoded_bytes_by_rank(tmp_path, state, commit, decoded):
    wire = receipt_fixture(tmp_path, ranks=2)
    scope = wire["scope"]
    scope.update(tessera_e4m3_decode_once=state, tessera_commit=commit)
    scope["operators"]["e/mod"] = op_row(FP8, "w", ("w",), (1024,)) | {"role_rows": [2], "columns": 2}
    scope["operators"]["pinned"] = op_row(FP8, "other", ("other",), (1024,), rank=1) | {"role_rows": [3], "columns": 4}
    rows = [dict(rank=rank, backing=name, byte_count=size, evidence="trials",
                 owners=[dict(operator=key, module=module, tensor=name)])
            for rank, key, module, weight, scale in [(0, "e/mod", "w", 4, 8), (1, "pinned", "other", 12, 12)]
            for name, size in (("decoded.weight", weight), ("decoded.scale", scale))] if decoded else []
    args = dict(scope=scope, ticks_per_ms=100, evidence=wire["evidence"], inventory_basis="decoded_copy_only",
                resident_inventory=rows)
    _, receipt = open_receipt(tmp_path, args)
    fmt = FP8 + "_R1024"
    block = BlockTopology(0, "g", "w", ("w",), "input", "mod")
    fixed = 24 if decoded else 0
    topology = build_sequential_topology([[block]], lambda *_: "unused", fixed_resident=(0, fixed))
    tables = dict(candidate_formats=[("e", fmt)],
                  byte_scope="frame", wire_bytes={("w", fmt): 10}, b2_losses={"w": {fmt: 0.1}},
                  isolated_phase_ms={(p, "e/mod"): Decimal("0.1") for p in PHASES})
    resident = {("w", fmt): (10+decoded, 0)}
    built = build_physical_schedule(topology, receipt, resident_bytes=resident, **tables)
    assert built.uniform_reference_stats[fmt] == dict(resident_bytes=10+decoded+fixed, resident_by_rank=[10+decoded, fixed],
        wire_bytes=10, loss_b2=str(Fraction.from_float(0.1)), isolated_ms=dict.fromkeys(PHASES, "1/10"))
    if decoded:
        for underpriced in ((0, 0), (100, 23)):
            with pytest.raises(ValueError, match="fixed resident bytes below census"):
                build_physical_schedule(replace(topology, fixed_resident=underpriced), receipt, resident_bytes=resident, **tables)
    with pytest.raises(ValueError, match="requires explicit resident bytes"):
        build_physical_schedule(topology, receipt, **tables)
    for flag in (False, True):
        with pytest.raises(ValueError, match="tessera_e4m3_decode_once"):
            assemble_commingling_receipt(**(args | {"scope": scope | {"tessera_e4m3_decode_once": flag}}))


def test_builder_refuses_unpriced_or_ambiguous_inputs(tmp_path):
    obs, tables = case(tmp_path)
    _, receipt = open_receipt(tmp_path, obs)
    topology, losses, wire, times = (tables[k] for k in ("topology", "b2_losses", "wire_bytes", "isolated_phase_ms"))
    cells = wire.keys() - {FIXED_FRAME}
    for changes, message in [
        (dict(b2_losses={k: v for k, v in losses.items() if k != "k0"}), "missing B2 unit"),
        (dict(b2_losses=losses | {"k0": {A: 1}}), "missing B2 loss"),
        (dict(b2_losses=losses | {"k0": {A: "-0.1", B: 100}}), "negative loss"),
        (dict(b2_losses=losses | {"k0": {A: float("nan"), B: 0}}), "finite price"),
        (dict(wire_bytes={k: v for k, v in wire.items() if k != ("0.pair", A)}), "missing wire bytes"),
        (dict(wire_bytes=wire | {("0.pair", A): 0}), "frame bytes must be an integer in \\[1,"),
        (dict(wire_bytes=wire | {FIXED_FRAME: 0}), "frame bytes must be an integer in \\[1,"),
        (dict(topology=replace(topology, fixed_wire_manifest={})), "fixed_wire_manifest total 0"),
        (dict(wire_bytes=wire | {FIXED_FRAME: 6}), "fixed_wire_manifest total 6"),
        (dict(topology=replace(topology, fixed_wire_manifest={"lm_head": A}), wire_bytes=wire | {("lm_head", A): 5}),
         "unattested or ambiguous fixed Tessera frame"),
        (dict(topology=replace(topology, fixed_wire_manifest={"adapter": B})), "unattested or ambiguous fixed Tessera frame"),
        (dict(topology=replace(topology, fixed_wire_manifest={"0.pair": A})), "overlaps a block module"),
        (dict(wire_bytes=wire | {("fixed.head", A): 100}), "outside quantizable topology"),
        (dict(isolated_phase_ms={k: v for k, v in times.items() if k != (D, "a/out")}), "missing isolated phase timing"),
        (dict(isolated_phase_ms=times | {(D, "a/out"): -1}), "negative loss or timing"),
        (dict(isolated_phase_ms=times | {(D, "a/out"): 0}), "isolated decode timing must be positive"),
        (dict(isolated_phase_ms=times | {(D, "a/out"): "Infinity"}), "finite price"),
        (dict(candidate_formats=[("missing", A), CANDIDATES[1]]), "missing operator"),
        (dict(resident_bytes={k: (0,) for k in cells}), "differ from census"),
        (dict(resident_bytes={k: (0, 0) for k in cells}), "tensor_parallel"),
        (dict(expected_scope_digest="0"*64), "scope digest mismatch"),
        (dict(topology=replace(topology, blocks=topology.blocks*2)), "duplicate block module"),
        (dict(topology=replace(topology, edges=(EdgeTopology("end", 0, 4),))), "edge index"),
        (dict(topology=replace(topology, fixed_resident=(13, 13))), "tensor_parallel"),
    ]:
        with pytest.raises(ValueError, match=message):
            build_physical_schedule(receipt=receipt, **(tables | changes))


@pytest.mark.parametrize("menu_mode", ["global", "per_block", "mixed"])
def test_module_cli_publishes_pinned_bytes_and_refuses_malformed_price_tables(tmp_path, menu_mode):
    if menu_mode == "global":
        observations, tables = case(tmp_path, hybrid=True)
    else:
        observations, tables = hybrid_case(tmp_path, inherit=menu_mode == "mixed")
    source, receipt = open_receipt(tmp_path, observations)
    spec = tables | dict(expected_scope=observations["scope"], topology=asdict(tables["topology"]))
    if menu_mode == "per_block":
        del spec["candidate_formats"]
    for block in spec["topology"]["blocks"]:
        if block["candidate_formats"] is None:
            del block["candidate_formats"]
    for name in ("wire_bytes", "isolated_phase_ms"):
        nested = {}
        for (outer, inner), v in spec[name].items():
            nested.setdefault(outer, {})[inner] = v
        spec[name] = nested
    def run(document, path):
        inputs = pin(tmp_path, "inputs", document)
        return subprocess.run([sys.executable, "-m", "prismaquant.pact_v2_schedule_builder", "--inputs", inputs.path,
            "--inputs-sha256", inputs.sha256, "--receipt", source.path, "--receipt-sha256", source.sha256, "--output", path],
            capture_output=True, text=True)

    output = tmp_path / "schedule.json"
    result = run(spec, output)
    assert result.returncode == 0, result.stderr
    built = build_physical_schedule(receipt=receipt, **tables)
    assert output.read_bytes() == built.raw_bytes and result.stdout.strip() == built.sha256
    assert json.loads(built.raw_bytes) == built.schedule
    assert write_physical_schedule(built, output) == PinnedFile(output, built.sha256)
    output.write_bytes(b"prior schedule")
    with pytest.raises(ValueError, match="existing schedule differs"):
        write_physical_schedule(built, output)
    assert output.read_bytes() == b"prior schedule"
    if menu_mode == "per_block":
        invalid_output = tmp_path / "invalid_global.json"
        for bad_global in ("ab", [["only_one"]], [["a", "NOT_A_TESSERA_FORMAT"]]):
            rejected = run(spec | {"candidate_formats": bad_global}, invalid_output)
            assert rejected.returncode == 2 and not rejected.stdout and not invalid_output.exists()
        return
    if menu_mode != "global":
        return
    invalid_output = tmp_path / "invalid.json"
    for document, field in [([], "inputs"), (spec | {"wire_bytes": []}, "wire_bytes"),
                            (spec | {"wire_bytes": {"0.conv": []}}, "wire_bytes.0.conv")]:
        rejected = run(document, invalid_output)
        assert rejected.returncode == 2 and f"{field} must be an object" in rejected.stderr
        assert not rejected.stdout and not invalid_output.exists()


def test_block_topology_normalizes_and_freezes_candidate_formats():
    with pytest.raises(ValueError, match="block candidate_formats must be a sequence"):
        BlockTopology(0, "g", "0.m", ("u",), "input", "op", candidate_formats="ab")
    caller_menu = [["a", A], ["b", B]]
    block = BlockTopology(0, "g", "0.m", ("u",), "input", "op", candidate_formats=caller_menu)
    caller_menu[0][0] = "mutated"
    caller_menu.append(["c", A])
    assert block.candidate_formats == (("a", A), ("b", B))


def test_fixed_manifest_derives_fixed_families_and_binds_selected_rung_census(tmp_path):
    # 1. Fixed BF16 Tessera frame derives fixed_families=(BF,), so FP4-only blocks require the mixed [BF, FP4] checkpoint.
    obs, tables = case(tmp_path)
    mixed_row = next(r for r in obs["checkpoint_rows"] if r["phase"] == D and len(r["active_set"]) == 2)
    del mixed_row["observation"]["held_out"]
    source, receipt = open_receipt(tmp_path, obs)
    fp4_only = tables | dict(
        candidate_formats=[("b", B)],
        b2_losses={u: {B: v[B]} for u, v in tables["b2_losses"].items()},
        wire_bytes={k: v for k, v in tables["wire_bytes"].items() if k[1] == B or k == FIXED_FRAME},
        isolated_phase_ms={k: v for k, v in tables["isolated_phase_ms"].items() if k[1].startswith("b/")},
    )
    built = build_physical_schedule(receipt=receipt, **fp4_only)
    assert built.schedule["fixed_families"] == [BF]
    doc = solve_and_publish_v2(
        schedule=write_physical_schedule(built, tmp_path / "fp4_with_fixed_bf.json"), receipt=source,
        expected_scope=obs["scope"], workload=decode_workload(), caps=WorkloadCaps(85, None, None, 10), objective="decode_ms")
    assert (doc["status"], doc["points"]) == ("coverage_error", []) and "active_set" in doc["first_refusal"]

    # 2. Alternative decoded rungs on a fixed module are NOT summed when fixed_wire_manifest selects one rung.
    wire = receipt_fixture(tmp_path, ranks=1)
    scope = wire["scope"]
    scope["tessera_e4m3_decode_once"] = "1"
    scope["operators"]["e/mod"] = op_row(FP8, "w", ("w",), (1024,)) | {"role_rows": [2], "columns": 2}
    scope["operators"]["fix_1024"] = op_row(FP8, "fixed", ("p",), (1024,)) | {"role_rows": [3], "columns": 4}
    scope["operators"]["fix_832"] = op_row(FP8, "fixed", ("p",), (832,)) | {"role_rows": [3], "columns": 4}
    rows = [
        dict(rank=0, backing=f"{key}/{name}", byte_count=size, evidence="trials",
             owners=[dict(operator=key, module=mod, tensor=name)])
        for key, mod, weight, scale in [("e/mod", "w", 4, 8), ("fix_1024", "fixed", 12, 12), ("fix_832", "fixed", 12, 12)]
        for name, size in (("decoded.weight", weight), ("decoded.scale", scale))
    ]
    _, alt_receipt = open_receipt(tmp_path, dict(scope=scope, ticks_per_ms=100, evidence=wire["evidence"],
                                                 inventory_basis="decoded_copy_only", resident_inventory=rows))
    fmt = FP8 + "_R1024"
    block = BlockTopology(0, "g", "w", ("w",), "input", "mod")
    topo = build_sequential_topology([[block]], lambda *_: "unused", fixed_wire=6, fixed_resident=(24,),
                                     fixed_wire_manifest={"fixed": fmt})
    exact = build_physical_schedule(
        topo, alt_receipt, b2_losses={"w": {fmt: 0.1}}, wire_bytes={("w", fmt): 10, ("fixed", fmt): 6},
        isolated_phase_ms={(p, "e/mod"): Decimal("0.1") for p in PHASES},
        resident_bytes={("w", fmt): (22,)}, candidate_formats=[("e", fmt)], byte_scope="frame")
    assert exact.schedule["fixed_families"] == [FP8]
    assert exact.uniform_reference_stats[fmt]["resident_by_rank"] == [46]
    with pytest.raises(ValueError, match="fixed resident bytes below census"):
        build_physical_schedule(
            replace(topo, fixed_resident=(23,)), alt_receipt, b2_losses={"w": {fmt: 0.1}},
            wire_bytes={("w", fmt): 10, ("fixed", fmt): 6},
            isolated_phase_ms={(p, "e/mod"): Decimal("0.1") for p in PHASES},
            resident_bytes={("w", fmt): (22,)}, candidate_formats=[("e", fmt)], byte_scope="frame")


def test_tp_site_expansion_binds_repeated_rank0_reader_labels_by_occurrence(tmp_path):
    wire = receipt_fixture(tmp_path, ranks=2)
    scope = wire["scope"]
    # Two modules share one rank-0 operator label ("a/shared") and have distinct rank-1 labels ("1/a/m1", "1/a/m2").
    scope["operators"]["a/shared"] = op_row(BF, "m1", ("r",), (1024,), rank=0, alias="q") | {"modules": ["m1", "m2"]}
    scope["operators"]["1/a/m1"] = op_row(BF, "m1", ("r",), (1024,), rank=1, alias="q")
    scope["operators"]["1/a/m2"] = op_row(BF, "m2", ("r",), (1024,), rank=1, alias="q")
    backings = [
        dict(rank=0, backing="0/m1", byte_count=10, owners=[dict(operator="a/shared", module="m1", tensor="weight")]),
        dict(rank=0, backing="0/m2", byte_count=10, owners=[dict(operator="a/shared", module="m2", tensor="weight")]),
        dict(rank=1, backing="1/m1", byte_count=10, owners=[dict(operator="1/a/m1", module="m1", tensor="weight")]),
        dict(rank=1, backing="1/m2", byte_count=10, owners=[dict(operator="1/a/m2", module="m2", tensor="weight")]),
    ]
    census = pin(tmp_path, "census_tp_rep", dict(scope_sha256=ComminglingScope.parse(scope).digest(),
                 modules={k: op["modules"] for k, op in scope["operators"].items()}, backings=backings))
    evidence = wire["evidence"] | {"resident_tensors": dict(path=census.path.name, byte_count=census.path.stat().st_size,
                                                            sha256=census.sha256)}
    site_rows = [
        dict(phase=p, site="dup", readers=["a/shared", "a/shared"], aliases=["q", "q"], observation=observation("-0.02"))
        for p in PHASES
    ] + [
        dict(phase=p, site="dup", readers=["1/a/m1", "1/a/m2"], aliases=["q", "q"], observation=observation("-0.02"))
        for p in PHASES
    ]
    ckpt_rows = [dict(phase=p, active_set=[BF], observation=observation("0")) for p in PHASES]
    _, receipt = open_receipt(tmp_path, dict(scope=scope, ticks_per_ms=100, evidence=evidence,
                                             inventory_basis="resident_tensors",
                                             resident_inventory=[r | {"evidence": "resident_tensors"} for r in backings],
                                             site_rows=site_rows, checkpoint_rows=ckpt_rows))
    block = BlockTopology(0, "g", "m1", ("u1",), "q", "shared",
                          additional_readers=(OperatorUse("shared", "m2", ("u2",)),),
                          sites={p: (("dup", ("shared", "shared"), ("q", "q")),) for p in PHASES})
    topo = build_sequential_topology([[block]], lambda *_: "unused", fixed_resident=(0, 0))
    built = build_physical_schedule(
        topo, receipt, b2_losses={"u1": {A: 0.1}, "u2": {A: 0.2}},
        wire_bytes={("m1", A): 10, ("m2", A): 10},
        isolated_phase_ms={(p, "a/shared"): Decimal("1") for p in PHASES},
        candidate_formats=[("a", A)], byte_scope="frame")
    rank_readers = [labels for _, labels, _ in built.schedule["blocks"][0][0]["sites"][D]]
    assert rank_readers == [["a/shared", "a/shared"], ["1/a/m1", "1/a/m2"]]


@pytest.mark.parametrize("ranks", [1, 2])
def test_large_stock_passthrough_and_fixed_frame_share_storage(tmp_path, ranks):
    observations, tables = case(tmp_path, ranks=ranks)
    ngram_bytes = 40_960_917_504
    scope = observations["scope"]
    backings = [{k: v for k, v in row.items() if k != "evidence"}
                for row in observations["resident_inventory"]]
    for rank in range(ranks):
        operator = f"stock-{rank}"
        scope["operators"][operator] = op_row("stock", "ngram", ("embed",), (1024,), rank=rank)
        owner = dict(operator=operator, module="ngram", tensor="weight")
        backings.append(dict(rank=rank, backing="ngram", byte_count=ngram_bytes // ranks, owners=[owner]))
        # The fixed adapter and each selected block also own this same seven-byte backing.
        next(b for b in backings if b["rank"] == rank and b["backing"] == "common")["owners"].append(
            owner | {"tensor": "shared"})
    census = pin(tmp_path, "large_census", dict(scope_sha256=ComminglingScope.parse(scope).digest(),
        modules={k: op["modules"] for k, op in scope["operators"].items()}, backings=backings))
    observations["evidence"]["resident_tensors"] = dict(path=census.path.name, sha256=census.sha256,
                                                         byte_count=census.path.stat().st_size)
    observations["resident_inventory"] = [row | {"evidence": "resident_tensors"} for row in backings]
    source, receipt = open_receipt(tmp_path, observations)
    topology = replace(tables.pop("topology"), fixed_resident=(13 + ngram_bytes // ranks,) * ranks,
                       fixed_wire_manifest={"adapter": A})
    built = build_physical_schedule(topology, receipt, **tables)
    assert built.schedule["fixed_wire"] == 5
    assert ["stock-0", "ngram"] in built.schedule["fixed_owners"]
    args = dict(schedule=write_physical_schedule(built, tmp_path / "schedule.json"), receipt=source,
                expected_scope=scope, workload=decode_workload(), caps=WorkloadCaps(61, None, None, 10),
                objective="decode_ms")
    doc = solve_and_publish_v2(**args)
    point, = doc["points"]
    assert point["wire_bytes"] == 61
    assert point["resident_by_rank"] == [n + ngram_bytes // ranks for n in [97, 101][:ranks]]
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    replay = replay_pareto_v2(doc, raw, bytes_sha256hex(raw), point_id=point["point_id"], **args)
    assert replay.assignment_sha256 == point["assignment_sha256"]


@pytest.mark.parametrize("extra_rung", [832, 3585, 4096])
def test_fixed_manifest_multi_rung_full_census_solves_replays_and_refuses_tampered_owners(tmp_path, extra_rung):
    observations, tables = hybrid_case(tmp_path)
    scope = observations["scope"]
    scope["operators"]["extra"] = op_row(BF, "adapter", ("proj",), (extra_rung,), rank=0)
    backings = [{k: v for k, v in row.items() if k != "evidence"} for row in observations["resident_inventory"]]
    backings.append(dict(rank=0, backing="extra/adapter", byte_count=99,
                         owners=[dict(operator="extra", module="adapter", tensor="weight")]))
    census = pin(tmp_path, "census_multi_fixed", dict(
        scope_sha256=ComminglingScope.parse(scope).digest(),
        modules={k: op["modules"] for k, op in scope["operators"].items()},
        backings=backings,
    ))
    observations["evidence"]["resident_tensors"] = dict(
        path=census.path.name, byte_count=census.path.stat().st_size, sha256=census.sha256
    )
    observations["resident_inventory"] = [row | {"evidence": "resident_tensors"} for row in backings]
    source, receipt = open_receipt(tmp_path, observations)

    built = build_physical_schedule(receipt=receipt, **tables)
    assert built.schedule["fixed_owners"] == [["fixed0", "adapter"], ["output", "lm_head"]]
    assert built.uniform_reference_stats[A]["resident_by_rank"] == [133]
    schedule = write_physical_schedule(built, tmp_path / "schedule_multi_fixed.json")
    assert PhysicalSchedule.read(schedule).fixed_owners == (("fixed0", "adapter"), ("output", "lm_head"))

    args = dict(schedule=schedule, receipt=source, expected_scope=scope, workload=decode_workload(),
                caps=WorkloadCaps(61, None, None, 10), objective="decode_ms")
    doc = solve_and_publish_v2(**args)
    assert doc["status"] == "complete", doc["first_refusal"]
    point, = doc["points"]
    assert point["resident_by_rank"] == [97]
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    replay = replay_pareto_v2(doc, raw, bytes_sha256hex(raw), point_id=point["point_id"], **args)
    assert replay.point_id == point["point_id"]
    if extra_rung > 3584:
        bad_pin = pin(tmp_path, "bound_extra", dict(built.schedule, fixed_owners=[["extra", "adapter"], ["output", "lm_head"]]))
        refused = solve_and_publish_v2(**(args | {"schedule": bad_pin}))
        assert (refused["status"], refused["points"]) == ("coverage_error", [])
        assert f"{BF}_R{extra_rung}" in refused["first_refusal"]
        return

    # Tampered fixed_owners (missing, duplicate, overlapping block, unknown owner, or omitted on ambiguous scope) fail closed.
    for bad_owners, expected_err in [
        ([["fixed0", "adapter"]], "fixed_owners does not match"),
        ([["fixed0", "adapter"], ["extra", "adapter"], ["output", "lm_head"]], "duplicate fixed owner"),
        ([["fixed0", "adapter"], ["output", "lm_head"], ["d/conv", "0.conv"]], "overlaps a block module"),
        ([["missing_op", "adapter"], ["output", "lm_head"]], "unknown fixed owner"),
        (None, "duplicate fixed owner"),
    ]:
        bad_doc = dict(built.schedule)
        if bad_owners is None:
            bad_doc.pop("fixed_owners", None)
        else:
            bad_doc["fixed_owners"] = bad_owners
        bad_pin = pin(tmp_path, f"bad_fixed_{abs(hash(expected_err))}", bad_doc)
        refused = solve_and_publish_v2(**(args | {"schedule": bad_pin}))
        assert (refused["status"], refused["points"]) == ("coverage_error", [])
        assert expected_err in refused["first_refusal"]
    for malformed in ("ab", [["only_one"]], [[123, "adapter"]]):
        bad_pin = pin(tmp_path, f"malformed_fixed_{abs(hash(repr(malformed)))}", dict(built.schedule, fixed_owners=malformed))
        with pytest.raises(ValueError, match="fixed_owners must be a list"):
            PhysicalSchedule.read(bad_pin)
    # Stripping fixed_families on a schedule with fixed Tessera owners cannot bypass mixed-family checkpoints.
    no_fam_pin = pin(tmp_path, "no_fixed_families", dict(built.schedule, fixed_families=[]))
    no_fam_refused = solve_and_publish_v2(**(args | {"schedule": no_fam_pin}))
    assert (no_fam_refused["status"], no_fam_refused["points"]) == ("coverage_error", [])
    assert "fixed_families" in no_fam_refused["first_refusal"]


def test_binder_checks_decoded_fixed_bytes_and_tp_fixed_owner_rung_agreement(tmp_path):
    # 1. Decoded-only schedule pinned with understated fixed_resident bytes fails closed in the binder.
    wire = receipt_fixture(tmp_path, ranks=1)
    scope = wire["scope"]
    scope["tessera_e4m3_decode_once"] = "1"
    scope["operators"]["e/mod"] = op_row(FP8, "w", ("w",), (1024,)) | {"role_rows": [2], "columns": 2}
    scope["operators"]["fix_1024"] = op_row(FP8, "fixed", ("p",), (1024,)) | {"role_rows": [3], "columns": 4}
    scope["operators"]["fix_832"] = op_row(FP8, "fixed", ("p",), (832,)) | {"role_rows": [3], "columns": 4}
    rows = [
        dict(rank=0, backing=f"{key}/{name}", byte_count=size, evidence="trials",
             owners=[dict(operator=key, module=mod, tensor=name)])
        for key, mod, weight, scale in [("e/mod", "w", 4, 8), ("fix_1024", "fixed", 12, 12), ("fix_832", "fixed", 12, 12)]
        for name, size in (("decoded.weight", weight), ("decoded.scale", scale))
    ]
    ckpt_rows = [dict(phase=p, active_set=[FP8], observation=observation("0")) for p in PHASES]
    source, receipt = open_receipt(tmp_path, dict(scope=scope, ticks_per_ms=100, evidence=wire["evidence"],
                                                  inventory_basis="decoded_copy_only", resident_inventory=rows,
                                                  checkpoint_rows=ckpt_rows))
    fmt = FP8 + "_R1024"
    block = BlockTopology(0, "g", "w", ("w",), "input", "mod")
    topo = build_sequential_topology([[block]], lambda *_: "unused", fixed_wire=6, fixed_resident=(24,),
                                     fixed_wire_manifest={"fixed": fmt})
    built = build_physical_schedule(
        topo, receipt, b2_losses={"w": {fmt: 0.1}}, wire_bytes={("w", fmt): 10, ("fixed", fmt): 6},
        isolated_phase_ms={(p, "e/mod"): Decimal("0.1") for p in PHASES},
        resident_bytes={("w", fmt): (22,)}, candidate_formats=[("e", fmt)], byte_scope="frame")
    ok_pin = write_physical_schedule(built, tmp_path / "decoded_ok.json")
    base_args = dict(receipt=source, expected_scope=scope, workload=decode_workload(),
                     caps=WorkloadCaps(20, (50,), None, 10), objective="decode_ms")
    ok_doc = solve_and_publish_v2(schedule=ok_pin, **base_args)
    assert ok_doc["status"] == "complete" and ok_doc["points"][0]["resident_by_rank"] == [46]
    short_pin = pin(tmp_path, "decoded_short", dict(built.schedule, fixed_resident=[23]))
    short_doc = solve_and_publish_v2(schedule=short_pin, **base_args)
    assert (short_doc["status"], short_doc["points"]) == ("coverage_error", [])
    assert "fixed resident bytes" in short_doc["first_refusal"]

    # 2. At TP=2, selecting R1024 on rank 0 and R832 on rank 1 for the same fixed module fails closed.
    tp2_root = tmp_path / "tp2"
    tp2_root.mkdir()
    obs2, tables2 = case(tp2_root, hybrid=True, ranks=2)
    scope2 = obs2["scope"]
    scope2["operators"]["fixed1_r832"] = op_row(BF, "adapter", ("proj",), (832,), rank=1)
    backings2 = [{k: v for k, v in r.items() if k != "evidence"} for r in obs2["resident_inventory"]]
    backings2.append(dict(rank=1, backing="fixed1_r832/adapter", byte_count=5,
                          owners=[dict(operator="fixed1_r832", module="adapter", tensor="weight")]))
    census2 = pin(tmp_path / "tp2", "census_tp2_fixed", dict(
        scope_sha256=ComminglingScope.parse(scope2).digest(),
        modules={k: op["modules"] for k, op in scope2["operators"].items()},
        backings=backings2,
    ))
    obs2["evidence"]["resident_tensors"] = dict(
        path=census2.path.name, byte_count=census2.path.stat().st_size, sha256=census2.sha256
    )
    obs2["resident_inventory"] = [r | {"evidence": "resident_tensors"} for r in backings2]
    src2, rcpt2 = open_receipt(tmp_path / "tp2", obs2)
    built2 = build_physical_schedule(receipt=rcpt2, **tables2)
    mismatched_owners = [["fixed0", "adapter"], ["fixed1_r832", "adapter"], ["output", "lm_head"]]
    bad_tp_pin = pin(tmp_path / "tp2", "bad_tp_fixed", dict(built2.schedule, fixed_owners=mismatched_owners))
    bad_tp_doc = solve_and_publish_v2(schedule=bad_tp_pin, receipt=src2, expected_scope=scope2,
                                      workload=decode_workload(), caps=WorkloadCaps(85, None, None, 10), objective="decode_ms")
    assert (bad_tp_doc["status"], bad_tp_doc["points"]) == ("coverage_error", [])
    assert "fixed owner format mismatch across ranks for adapter" in bad_tp_doc["first_refusal"]


@pytest.mark.parametrize("with_manifest", [True, False])
def test_unlisted_fixed_tessera_owner_requires_mixed_checkpoint_with_and_without_manifest(tmp_path, with_manifest):
    # Builder and binder must agree on all non-stock fixed owners (manifest + unlisted) and refuse omitted checkpoints.
    wire = receipt_fixture(tmp_path, ranks=1)
    scope = wire["scope"]
    scope["tessera_e4m3_decode_once"] = "0"
    scope["operators"]["b/w"] = op_row(FP4, "w", ("w",), (896,))
    scope["operators"]["unlisted_fp8"] = op_row(FP8, "pinned_fp8", ("p",), (1024,))
    if with_manifest:
        scope["operators"]["fix_bf"] = op_row(BF, "adapter", ("a",), (1024,))
    active_sets = [[FP4], [BF, FP4, FP8] if with_manifest else [FP4, FP8]]
    ckpts = []
    for p in PHASES:
        for aset in active_sets:
            obs = observation("0")
            if len(aset) > 1:
                obs["held_out"] = dict(mean_ms=0, ci95_ms=["-0.01", "0.01"], matched_aa_q95_ms="0.01")
            ckpts.append(dict(phase=p, active_set=aset, observation=obs))
    obs_args = dict(scope=scope, ticks_per_ms=100, evidence=wire["evidence"],
                    inventory_basis="decoded_copy_only", resident_inventory=[], checkpoint_rows=ckpts)
    source, receipt = open_receipt(tmp_path, obs_args)
    block = BlockTopology(0, "g", "w", ("w",), "input", "w")
    topo = build_sequential_topology(
        [[block]], lambda *_: "unused",
        fixed_wire=6 if with_manifest else 0, fixed_resident=(0,),
        fixed_wire_manifest={"adapter": A} if with_manifest else {},
    )
    wires = {("w", B): 10} | ({("adapter", A): 6} if with_manifest else {})
    built = build_physical_schedule(
        topo, receipt, b2_losses={"w": {B: 0.1}}, wire_bytes=wires,
        isolated_phase_ms={(p, "b/w"): Decimal("0.1") for p in PHASES},
        resident_bytes={("w", B): (10,)}, candidate_formats=[("b", B)], byte_scope="frame",
    )
    expected_fixed_fams = sorted([BF, FP8] if with_manifest else [FP8])
    assert built.schedule["fixed_families"] == expected_fixed_fams
    sched_pin = write_physical_schedule(built, tmp_path / f"sched_m{int(with_manifest)}.json")
    solve_args = dict(receipt=source, expected_scope=scope, workload=decode_workload(),
                      caps=WorkloadCaps(20, (20,), None, 10), objective="decode_ms")
    ok = solve_and_publish_v2(schedule=sched_pin, **solve_args)
    assert ok["status"] == "complete", ok["first_refusal"]
    # Dropping fixed_families on a separately pinned schedule cannot bypass the mixed checkpoint even when manifest is empty.
    tampered = pin(tmp_path, f"tampered_m{int(with_manifest)}", dict(built.schedule, fixed_families=[]))
    refused = solve_and_publish_v2(schedule=tampered, **solve_args)
    assert (refused["status"], refused["points"]) == ("coverage_error", []) and "fixed_families" in refused["first_refusal"]
    # Holding the mixed checkpoint causes the builder's schedule to fail closed.
    obs_args["checkpoint_rows"] = [r for r in ckpts if len(r["active_set"]) == 1]
    held_src, _ = open_receipt(tmp_path, obs_args)
    held = solve_and_publish_v2(schedule=sched_pin, **(solve_args | {"receipt": held_src}))
    assert (held["status"], held["points"]) == ("coverage_error", []) and "active_set" in held["first_refusal"]


def test_rank_lookup_uses_the_activation_operator(tmp_path):
    from prismaquant.activation_operators import FP8_T2, candidate_format
    from prismaquant.pact_v2_schedule_builder import _MeasuredOptions

    wire = receipt_fixture(tmp_path, ranks=2)
    wire["scope"]["tessera_e4m3_decode_once"] = "0"
    for rank in range(2):
        for tag, operator in (("t1", None), ("t2", FP8_T2)):
            row = op_row(FP8, "module", ("proj",), (1024,), rank=rank)
            if operator is not None:
                row["activation_contract"] = operator
            wire["scope"]["operators"][f"{rank}/{tag}"] = row
    source = pin(tmp_path, "receipt", wire)
    receipt = load_commingling_penalties(source.path, expected_sha256=source.sha256,
                                         expected_scope=wire["scope"])
    measured = _MeasuredOptions(receipt, {}, {}, {}, {})
    reader = OperatorUse("0/t2", "module", ("x",))
    t2 = candidate_format(f"{FP8}_R1024", FP8_T2)
    assert list(measured.bindings(reader, "0/t2", t2, "input")) == [
        OperatorUse("0/t2", "module", ("x",)),
        OperatorUse("1/t2", "module", ("x",)),
    ]
    with pytest.raises(ValueError, match="format or role order width"):
        list(measured.bindings(reader, "0/t1", t2, "input"))


def test_negative_tuple_extension_count_refuses_uniform_schedule(tmp_path):
    receipt_args, schedule_args = case(tmp_path)
    _, receipt = open_receipt(tmp_path, receipt_args)
    from prismaquant.pact_v2_mixed_domain import ComposedBlockMenu
    with pytest.raises(ValueError, match="tuple_extensions"):
        ComposedBlockMenu((), -1)
    with pytest.raises(TypeError, match="extra_block_options"):
        build_physical_schedule(receipt=receipt, extra_block_options={0: ()}, **schedule_args)
