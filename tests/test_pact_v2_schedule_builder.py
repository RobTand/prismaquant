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

from prismaquant.commingling_receipt import ComminglingScope, load_commingling_penalties
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from prismaquant.pact_v2_binder import (
    OperatorUse, PhysicalSchedule, PinnedFile, WorkloadCaps, decode_workload, replay_pareto_v2, solve_and_publish_v2,
)
from prismaquant.pact_v2_schedule_builder import (
    BlockTopology, EdgeTopology, assemble_commingling_receipt, build_physical_schedule,
    build_sequential_topology, write_physical_schedule,
)
from tests.pact_v2_fixtures import BF, D, FP4, FP8, PHASES, op_row, pin, receipt_fixture

A, B = BF + "_R1024", FP4 + "_R896"
CANDIDATES = (("a", A), ("b", B))


def observation(mean, **changes):
    return dict(mean_ms=mean, ci95_ms=[mean, mean], matched_aa_q95_ms="0.01",
                evidence="trials", aa_evidence="trials") | changes


def case(root, *, hybrid=False, ranks=1):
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
                                         fixed_wire=5, fixed_resident=(13,) * ranks)
    template = receipt_fixture(root, ranks=ranks)
    scope, evidence = template["scope"], template["evidence"]
    if hybrid:
        scope.update(structure="routed_moe", routing_trace_sha256="a"*64, routing_histogram={"bank": 3})
    losses, wire, isolated, backings, shared = {}, {}, {}, [], [[] for _ in range(ranks)]
    for rank in range(ranks):
        fixed = f"fixed{rank}"
        scope["operators"][fixed] = op_row(BF, "norm", ("norm",), (1024,), rank=rank)
        shared[rank].append(dict(module="norm", operator=fixed, tensor="table"))
        for group in topology.blocks:
            for reader in group.readers:
                for tag, fmt in CANDIDATES:
                    key = f"{tag}/{reader.operator}" if rank == 0 else f"{rank}/{tag}/{reader.operator}"
                    roles = tuple(f"role{i}" for i in range(len(reader.members)))
                    family, rung = ((BF, 1024) if fmt == A else (FP4, 896))
                    op = op_row(family, reader.module, roles, (rung,)*len(roles), rank=rank)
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
            checkpoints.append(dict(phase=p, active_set=families, observation=observation("-0.02")))
        if hybrid:
            for tag, _ in CANDIDATES:
                sites.append(dict(phase=p, site="branch", readers=[f"{tag}/shared", f"{tag}/routed"], aliases=["q", "q"],
                                  observation=observation("-0.04")))
    receipt_args = dict(scope=scope, ticks_per_ms=100, evidence=evidence, inventory_basis="resident_tensors",
                        resident_inventory=[r | {"evidence": "resident_tensors"} for r in backings],
                        boundary_rows=boundaries, site_rows=sites, checkpoint_rows=checkpoints)
    schedule_args = dict(topology=topology, b2_losses=losses, wire_bytes=wire, isolated_phase_ms=isolated,
                         candidate_formats=CANDIDATES, byte_scope="tsrfuse1_served_window_frame_bytes")
    return receipt_args, schedule_args


def open_receipt(root, args):
    built = assemble_commingling_receipt(**args)
    source = PinnedFile(root / "receipt.json", built.sha256)
    source.path.write_bytes(built.raw_bytes)
    receipt = load_commingling_penalties(source.path, expected_sha256=source.sha256, expected_scope=args["scope"])
    return source, receipt


@pytest.mark.parametrize("hybrid,ranks", [(False, 1), (False, 2), (True, 1)])
def test_physical_trace_solves_and_replays(tmp_path, hybrid, ranks):
    observations, tables = case(tmp_path, hybrid=hybrid, ranks=ranks)
    receipt_pin, receipt = open_receipt(tmp_path, observations)
    rng = Random(5576)
    for key in ("site_rows", "boundary_rows", "checkpoint_rows", "resident_inventory"):
        rng.shuffle(observations[key])
    assert assemble_commingling_receipt(**observations).raw_bytes == receipt_pin.path.read_bytes()
    built = build_physical_schedule(receipt=receipt, **tables)
    entries = list(tables["wire_bytes"].items())
    rng.shuffle(entries)
    assert build_physical_schedule(receipt=receipt, **(tables | {"wire_bytes": dict(entries)})).raw_bytes == built.raw_bytes
    declared = {cell: tuple((37 if cell[1] == A else 25) + rank for rank in range(ranks)) for cell in tables["wire_bytes"]}
    assert build_physical_schedule(receipt=receipt, resident_bytes=declared, **tables).raw_bytes == built.raw_bytes
    schedule = write_physical_schedule(built, tmp_path / "new" / "schedule.json")
    assert schedule.sha256 == bytes_sha256hex(schedule.path.read_bytes()) == DIRECT_ASCII_STRICT.sha256(built.schedule)
    assert PhysicalSchedule.read(schedule).scope_digest == ComminglingScope.parse(observations["scope"]).digest()
    args = dict(schedule=schedule, receipt=receipt_pin, expected_scope=observations["scope"], workload=decode_workload(),
                caps=WorkloadCaps(85, None, None, 10), objective="decode_ms")
    doc = solve_and_publish_v2(**args)
    assert doc["status"] == "complete", doc["first_refusal"]
    point, = doc["points"]
    if hybrid:
        assignment = dict(c=B, q=A, k=A, s=B, r=B)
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
    uniform = built.uniform_reference_stats[B]
    assert uniform["wire_bytes"] == 53 and uniform["resident_by_rank"] == [85, 89][:ranks]
    assert uniform["isolated_ms"] == dict.fromkeys(PHASES, "8")
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    replay = replay_pareto_v2(doc, raw, bytes_sha256hex(raw), point_id=point["point_id"], **args)
    assert replay.assignment_sha256 == DIRECT_ASCII_STRICT.sha256(assignment)


def test_held_out_checkpoint_uses_unrounded_equivalence_band(tmp_path):
    observations, tables = case(tmp_path)
    row = next(r for r in observations["checkpoint_rows"] if r["phase"] == D and len(r["active_set"]) == 2)
    summary = dict(mean_ms="0.0101", ci95_ms=["-0.0101", "0.0101"], matched_aa_q95_ms="0.0101")
    row["observation"]["held_out"] = summary
    _, admitted = open_receipt(tmp_path, observations)
    key = frozenset((BF, FP4))
    assert next(r.price for r in admitted.checkpoint_rows if (r.phase, r.key) == (D, key)).admitted_ticks == -2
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


@pytest.mark.parametrize("state,decoded", [("unset", 12), ("0", 0), ("1", 12)])
def test_three_states_bind_only_attested_decoded_bytes(tmp_path, state, decoded):
    wire = receipt_fixture(tmp_path)
    scope = wire["scope"]
    scope["tessera_e4m3_decode_once"] = state
    scope["operators"]["e/mod"] = op_row(FP8, "w", ("w",), (1024,)) | {"role_rows": [2], "columns": 2}
    rows = [dict(rank=0, backing=name, byte_count=size, evidence="trials",
                 owners=[dict(operator="e/mod", module="w", tensor=name)])
            for name, size in (("decoded.weight", 4), ("decoded.scale", 8))] if decoded else []
    args = dict(scope=scope, ticks_per_ms=100, evidence=wire["evidence"], inventory_basis="decoded_copy_only",
                resident_inventory=rows)
    _, receipt = open_receipt(tmp_path, args)
    fmt = FP8 + "_R1024"
    block = BlockTopology(0, "g", "w", ("w",), "input", "mod")
    tables = dict(topology=build_sequential_topology([[block]], lambda *_: "unused"), candidate_formats=[("e", fmt)],
                  byte_scope="frame", wire_bytes={("w", fmt): 10}, b2_losses={"w": {fmt: 0.1}},
                  isolated_phase_ms={(p, "e/mod"): Decimal("0.1") for p in PHASES})
    built = build_physical_schedule(receipt=receipt, resident_bytes={("w", fmt): (10+decoded,)}, **tables)
    assert built.uniform_reference_stats[fmt] == dict(resident_bytes=10+decoded, resident_by_rank=[10+decoded],
        wire_bytes=10, loss_b2=str(Fraction.from_float(0.1)), isolated_ms=dict.fromkeys(PHASES, "1/10"))
    with pytest.raises(ValueError, match="requires explicit resident bytes"):
        build_physical_schedule(receipt=receipt, **tables)
    for flag in (False, True):
        with pytest.raises(ValueError, match="tessera_e4m3_decode_once"):
            assemble_commingling_receipt(**(args | {"scope": scope | {"tessera_e4m3_decode_once": flag}}))


def test_builder_refuses_unpriced_or_ambiguous_inputs(tmp_path):
    obs, tables = case(tmp_path)
    _, receipt = open_receipt(tmp_path, obs)
    topology, losses, wire, times = (tables[k] for k in ("topology", "b2_losses", "wire_bytes", "isolated_phase_ms"))
    for changes, message in [
        (dict(b2_losses={k: v for k, v in losses.items() if k != "k0"}), "missing B2 unit"),
        (dict(b2_losses=losses | {"k0": {A: 1}}), "missing B2 loss"),
        (dict(b2_losses=losses | {"k0": {A: "-0.1", B: 100}}), "negative loss"),
        (dict(b2_losses=losses | {"k0": {A: float("nan"), B: 0}}), "finite price"),
        (dict(wire_bytes={k: v for k, v in wire.items() if k != ("0.pair", A)}), "missing wire bytes"),
        (dict(wire_bytes=wire | {("fixed.head", A): 100}), "outside quantizable topology"),
        (dict(isolated_phase_ms={k: v for k, v in times.items() if k != (D, "a/out")}), "missing isolated phase timing"),
        (dict(isolated_phase_ms=times | {(D, "a/out"): -1}), "negative loss or timing"),
        (dict(isolated_phase_ms=times | {(D, "a/out"): "Infinity"}), "finite price"),
        (dict(candidate_formats=[("missing", A), CANDIDATES[1]]), "missing operator"),
        (dict(resident_bytes={k: (0,) for k in wire}), "differ from census"),
        (dict(resident_bytes={k: (0, 0) for k in wire}), "tensor_parallel"),
        (dict(expected_scope_digest="0"*64), "scope digest mismatch"),
        (dict(topology=replace(topology, blocks=topology.blocks*2)), "duplicate block module"),
        (dict(topology=replace(topology, edges=(EdgeTopology("end", 0, 4),))), "edge index"),
        (dict(topology=replace(topology, fixed_resident=(13, 13))), "tensor_parallel"),
    ]:
        with pytest.raises(ValueError, match=message):
            build_physical_schedule(receipt=receipt, **(tables | changes))


def test_module_cli_publishes_exact_pinned_bytes(tmp_path):
    observations, tables = case(tmp_path, hybrid=True)
    source, receipt = open_receipt(tmp_path, observations)
    spec = tables | dict(expected_scope=observations["scope"], topology=asdict(tables["topology"]))
    for name in ("wire_bytes", "isolated_phase_ms"):
        nested = {}
        for (outer, inner), v in spec[name].items():
            nested.setdefault(outer, {})[inner] = v
        spec[name] = nested
    inputs, output = pin(tmp_path, "inputs", spec), tmp_path / "schedule.json"
    result = subprocess.run([sys.executable, "-m", "prismaquant.pact_v2_schedule_builder", "--inputs", inputs.path,
        "--inputs-sha256", inputs.sha256, "--receipt", source.path, "--receipt-sha256", source.sha256, "--output", output],
        capture_output=True, text=True, check=True)
    built = build_physical_schedule(receipt=receipt, **tables)
    assert output.read_bytes() == built.raw_bytes and result.stdout.strip() == built.sha256
    assert json.loads(built.raw_bytes) == built.schedule
    assert write_physical_schedule(built, output) == PinnedFile(output, built.sha256)
    output.write_bytes(b"prior schedule")
    with pytest.raises(ValueError, match="existing schedule differs"):
        write_physical_schedule(built, output)
    assert output.read_bytes() == b"prior schedule"
