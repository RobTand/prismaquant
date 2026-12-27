"""CPU-only proposal publication and replay. All menus fit in one bounded binder fixture."""
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest


from prismaquant import allocator, pact_v2_cli, prefill_frontier as frontier, select_validated_frontier as selector
from prismaquant import validate_assignments_kl as validator
from prismaquant.digests import DIRECT_ASCII_STRICT, DIRECT_UTF8_STRICT, bytes_sha256hex
from prismaquant.footprint import whole_artifact_budget_stamp
from prismaquant.layer_config import LAYER_CONFIG_META_KEY, load_assignment, prefill_frontier_replay_claim
from prismaquant.commingling_receipt import ComminglingScope
from prismaquant.pact_exact_v2 import Limits, solve_pact_v2
from prismaquant.pact_campaign_mixed import pqx_block_options
from prismaquant.pact_v2_binder import PQX_BYTE_SCOPE, ReplayBindingCache
from prismaquant.pact_v2_binder import BlockOption, OperatorUse, TraceEdge, decode_workload, prefill_workload, solve_and_publish_v2
from prismaquant.schemas import validate_layer_config_payload
from tests.pact_v2_fixtures import (
    BF, CELLS, D, FP4, FP8, P, WIDE, one_block,
    op_row, pin, price, receipt_fixture, register,
)

@pytest.fixture
def menu(tmp_path):
    return SimpleNamespace(root=tmp_path)


def schedule_for(spec):
    units = {f"model.layers.{i}.proj": dict(structure="dense", in_features=128, out_features=128)
             for i in range(3)}
    costs = {name: {fmt: dict(b2=loss, phase_ms={str(m): ms for m, _ in spec.active})
                    for fmt, loss, ms in (("EXL3_K3", 3 + i, "0.01"), ("EXL3_K4", 2, "0.02"))}
             for i, name in enumerate(units)}
    blocks = list(pqx_block_options(units, costs, gated=True, degree=1, phase_ms={}))
    fixed = dict(fixed_wire=0, fixed_resident=[0])
    return dict(lane="pqx", byte_scope=PQX_BYTE_SCOPE, units=units, blocks=blocks, fixed=fixed, **fixed)

STANDING = dict(research_only=True, certifies_placement=False, certifies_p95=False, selection_status="proposal")
FILE_FLAGS = {"schedule": "physical-schedule", "workload": "workload"}


@pytest.mark.parametrize("args,flag", [([], "--assignments-dir"), (["replay"], "--layer-config")])
def test_help_without_binder(args, flag):
    script = """
import sys
class NoBinder:
    def find_spec(self, name, path=None, target=None):
        if name == "prismaquant.pact_v2_binder":
            raise AssertionError(name)
sys.meta_path.insert(0, NoBinder())
from prismaquant import pact_v2_cli
pact_v2_cli.build_parser()
sys.exit(pact_v2_cli.main())
"""
    result = subprocess.run([sys.executable, "-S", "-c", script, *args, "--help"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout and flag in result.stdout


@pytest.mark.parametrize("command,flag", [([], "--assignments-dir"), (["replay"], "--layer-config")])
def test_module_refuses_external_receipt(tmp_path, command, flag):
    env = {"PYTHONPATH": f"{tmp_path}:{Path(pact_v2_cli.__file__).resolve().parents[1]}"}

    def run(*argv):
        return subprocess.run([sys.executable, "-m", "prismaquant.pact_v2_cli", *command, *argv], cwd=tmp_path,
                              env=env, capture_output=True, text=True, timeout=30)

    help_text = run("--help")
    assert help_text.returncode == 0 and flag in help_text.stdout, help_text.stderr
    args = ["--frontier", "in", "--layer-config", "out"] if command else ["--output", "out"]
    for name in FILE_FLAGS.values():
        args.extend([f"--pact-{name}", "in", f"--pact-{name}-sha256", "0" * 64])
    result = run(*args, "--pact-commingling-receipt", "receipt", "--pact-objective", "decode_ms", "--pact-wire-cap-bytes", "1", "--pact-latency-cap-ms", "1")
    assert result.returncode == 2 and "PQX refuses --pact-commingling-receipt" in result.stderr, result.stderr
    assert "Traceback" not in result.stderr and not (tmp_path / "out").exists()


def cli_inputs(case, *, spec=None, goal="optimum", objective="decode_ms", caps=WIDE, limits=Limits()):
    spec = spec or decode_workload()
    inputs = dict(schedule=pin(case.root, "menu", schedule_for(spec)), workload=pin(case.root, "workload", asdict(spec)),
                  objective=objective, goal=goal, caps=caps, limits=limits)
    argv = ["--pact-goal", goal, "--pact-objective", objective,
            "--pact-wire-cap-bytes", str(caps.wire), "--pact-latency-cap-ms", str(caps.latency_ms),
            "--pact-max-states", str(limits.max_states), "--pact-max-transitions", str(limits.max_transitions),
            "--pact-max-dominance-checks", str(limits.max_dominance_checks)]
    for key, name in FILE_FLAGS.items():
        argv.extend([f"--pact-{name}", str(inputs[key].path), f"--pact-{name}-sha256", inputs[key].sha256])
    for name in ("resident", "placement"):
        values = getattr(caps, name)
        if values is not None:
            argv.extend([f"--pact-{name}-cap-bytes", ",".join(map(str, values))])
    return inputs, argv


def run_cli(case, *, status="complete", **kwargs):
    inputs, argv = cli_inputs(case, **kwargs)
    path, assignments = case.root / "frontier.json", case.root / "assignments"
    code = pact_v2_cli.main(["--output", str(path), "--assignments-dir", str(assignments), *argv])
    assert code == (0 if status == "complete" else 2)
    expected = solve_and_publish_v2(**inputs)
    assert path.read_bytes() == DIRECT_ASCII_STRICT.encoded(expected)
    assert expected["schema"] == pact_v2_cli.SCHEMA == "prismaquant.pact_frontier.v2"
    assert expected["status"] == status
    return expected, path, assignments, argv


@pytest.mark.parametrize("objective,spec", [("decode_ms", decode_workload()), ("prefill_ms", prefill_workload(2048))])
@pytest.mark.parametrize("goal", ["optimum", "frontier"])
def test_publishes_exact_points(menu, objective, spec, goal):
    doc, _, directory, _ = run_cli(menu, spec=spec, objective=objective, goal=goal)
    assert doc.items() >= STANDING.items()
    if goal == "optimum":
        point, = doc["points"]
        assert set(point["assignment"].values()) == {"EXL3_K4"}
        assert point["loss"] == 6 * doc["loss_scale"]
    expected = {p["point_id"]: p for p in doc["points"]}
    assert expected
    for path in directory.iterdir():
        raw = path.read_bytes()
        assert path.stem == bytes_sha256hex(raw)
        payload = json.loads(raw)
        meta = payload.pop(LAYER_CONFIG_META_KEY)
        assert meta["schema"] == "prismaquant.pact_v2_assignment.v1"
        p = expected.pop(meta["point_id"])
        assert meta.items() >= STANDING.items() and payload == p["assignment"]
        assert meta["assignment_sha256"] == p["assignment_sha256"] == DIRECT_ASCII_STRICT.sha256(payload)
        assert all(meta[k] == doc[k] for k in ("scope_digest", "receipt_sha256", "schedule_sha256"))
        with pytest.raises(ValueError, match="requires replay"):
            prefill_frontier_replay_claim(meta)
    assert not expected


def test_cli_replays_the_latency_selection_by_default(menu):
    inputs, argv = cli_inputs(menu, goal="frontier")
    output = menu.root / "latency.json"
    argv += ["--pact-max-loss-rel", "1/200"]
    assert pact_v2_cli.main(["--output", str(output), *argv]) == 0
    raw = output.read_bytes()
    doc = solve_and_publish_v2(**inputs, max_loss_rel="1/200")
    assert raw == DIRECT_ASCII_STRICT.encoded(doc)
    point = next(p for p in doc["points"] if p["point_id"] == doc["selected_point_id"])
    proposal = menu.root / "proposal.json"
    assert pact_v2_cli.replay_main(["--frontier", str(output), "--layer-config", str(proposal), *argv]) == 0
    assert load_assignment(proposal) == point["assignment"]


def test_cli_replays_any_published_point_and_refuses_tampering(menu, capsys):
    doc, path, _, argv = run_cli(menu, goal="frontier", limits=Limits(max_dominance_checks=5000))
    first, point, *_ = doc["points"]
    output = menu.root / "recipe.json"
    own = ["--frontier", str(path), "--layer-config", str(output)]
    by_id = ["--point-id", point["point_id"]]
    by_digest = ["--assignment-sha256", point["assignment_sha256"]]
    expected_digest = bytes_sha256hex(path.read_bytes())
    for selector_args in (by_id, by_digest, by_id + by_digest, [*by_id, "--frontier-sha256", expected_digest]):
        assert pact_v2_cli.replay_main([*own, *selector_args, "--", *argv]) == 0
        meta = validate_layer_config_payload(json.loads(output.read_bytes()))[LAYER_CONFIG_META_KEY]
        assert load_assignment(output) == point["assignment"] and meta.items() >= STANDING.items()
        replay = prefill_frontier_replay_claim(meta)["prefill_frontier_replay"]
        assert (replay["schema"], replay["point_id"], replay["assignment_sha256"]) == (
            frontier.REPLAY_SCHEMA, point["point_id"], point["assignment_sha256"])
        assert replay["frontier_sha256"] == bytes_sha256hex(path.read_bytes())
        assert all(replay[k] == doc[k] for k in ("receipt_sha256", "schedule_sha256", "workload_sha256", "workload_file_sha256"))
        output.unlink()

    def refuses(args):
        with pytest.raises(SystemExit) as err:
            pact_v2_cli.replay_main(own + args)
        assert err.value.code == 2 and not output.exists()

    refuses(by_id)
    refuses([*by_id, "--", *argv, "--pact-max-dominance-checks", "4999"])
    assert "frontier replay differs" in capsys.readouterr().err
    refuses([*by_id, "--frontier-sha256", "0" * 64, "--", *argv])
    assert "frontier SHA-256 mismatch" in capsys.readouterr().err
    refuses([*by_id, "--frontier-sha256", "A" * 64, "--", *argv])
    assert "expected a lowercase SHA-256" in capsys.readouterr().err
    refuses([*by_id, "--assignment-sha256", first["assignment_sha256"], "--", *argv])
    for name in FILE_FLAGS.values():
        file = Path(argv[argv.index(f"--pact-{name}") + 1])
        raw = file.read_bytes()
        file.write_bytes(raw + b" ")
        refuses([*by_id, "--", *argv])
        file.write_bytes(raw)
    raw = path.read_bytes()
    for changed in (raw + b"\n", DIRECT_ASCII_STRICT.encoded(doc | {"goal": "optimum"})):
        path.write_bytes(changed)
        refuses([*by_id, "--", *argv])
    path.write_bytes(raw + b"\n")
    pin_args = ["--frontier-sha256", bytes_sha256hex(raw + b"\n")]
    assert pact_v2_cli.replay_main([*own, *by_id, *pin_args, "--", *argv]) == 0
    assert load_assignment(output) == point["assignment"]
    output.unlink()
    path.write_bytes(raw)
    output.symlink_to(menu.root / "missing")
    refuses([*by_id, "--", *argv])
    assert output.is_symlink()
    output.unlink()
    output.write_bytes(b"keep")
    with pytest.raises(SystemExit):
        pact_v2_cli.replay_main([*own, *by_id, "--", *argv])
    assert output.read_bytes() == b"keep"


def test_default_optimum_reuses_its_sidecar_and_replays_without_a_selector(menu):
    doc, path, directory, argv = run_cli(menu)
    args = argv[2:]  # Omit the explicit optimum goal.
    own = ["--output", str(path), "--assignments-dir", str(directory), "--"]
    command = [sys.executable, "-m", "prismaquant.pact_v2_cli"]
    subprocess.run(command + own + args, check=True)
    sidecar, = directory.iterdir()
    original = path.read_bytes()
    assert original == DIRECT_ASCII_STRICT.encoded(doc)
    output = menu.root / "optimum.json"
    subprocess.run([*command, "replay", "--frontier", str(path), "--layer-config", str(output), "--", *args], check=True)
    assert load_assignment(output) == doc["points"][0]["assignment"]
    sidecar.write_bytes(b"occupied")
    with pytest.raises(SystemExit):
        pact_v2_cli.main(own + args)
    assert sidecar.read_bytes() == b"occupied" and path.read_bytes() == original


@pytest.mark.parametrize("status", ["infeasible", "search_limit"])
def test_diagnostic_without_assignments(menu, status):
    doc, _, directory, _ = run_cli(menu, status=status, caps=replace(WIDE, wire=0) if status == "infeasible" else WIDE,
                                   limits=Limits(max_transitions=1) if status == "search_limit" else Limits())
    assert doc["points"] == [] and not list(directory.glob("*"))


def test_frontier_stops_at_the_cli_dominance_budget(menu):
    doc, _, _, _ = run_cli(menu, goal="frontier", limits=Limits(max_dominance_checks=1), status="search_limit")
    assert doc["points"] == [] and doc["counters"]["dominance_checks"] == 1
    assert "max_dominance_checks" in doc["first_refusal"]


def test_cli_refuses_missing_mixed_and_invalid_inputs(menu, capsys):
    _, argv = cli_inputs(menu)
    with pytest.raises(SystemExit):
        pact_v2_cli.main(argv)
    assert "required: --output" in capsys.readouterr().err
    output = ["--output", str(menu.root / "frontier.json")]
    for i, flag in enumerate(argv):
        if flag in ("--pact-objective", "--pact-wire-cap-bytes", "--pact-latency-cap-ms") or any(
                flag in (f"--pact-{n}", f"--pact-{n}-sha256") for n in FILE_FLAGS.values()):
            with pytest.raises(SystemExit):
                pact_v2_cli.main(output + argv[:i] + argv[i + 2:])
    for name in FILE_FLAGS.values():
        with pytest.raises(SystemExit):
            pact_v2_cli.main([*output, *argv, f"--pact-{name}-sha256", "F" * 64])
    for flag, bad in {"latency-cap-ms": ["nan", "inf", "-1/2", "1/0", "true", "1e-1000"], "wire-cap-bytes": ["-1", "1.5"],
                      "resident-cap-bytes": ["1,-3"], "placement-cap-bytes": ["1,"], "objective": ["fast"],
                      "execution-mode": ["graph"], "goal": ["best"], "max-states": ["0"], "max-transitions": ["-1"],
                      "max-dominance-checks": ["0", "-1"],
                      "shape-table": ["old"], "regime": ["1"], "tensor-parallel": ["1"],
                      "baseline-assignment": ["old"], "baseline-sha256": ["a" * 64]}.items():
        for value in bad:
            with pytest.raises(SystemExit):
                pact_v2_cli.main([*output, *argv, f"--pact-{flag}={value}"])
    legacy = ["--probe", "p", "--costs", "c", "--layer-config", "l", "--pareto-csv", "s"]
    with pytest.raises(SystemExit):
        allocator.main(legacy + ["--pact-goal", "optimum"])
    assert "unrecognized arguments: --pact-goal" in capsys.readouterr().err
    assert not frontier.is_pact_argv(["--pact-selection-mode=pareto-v2"])
    assert not frontier.is_pact_argv(["--pact-commingling-receipt", "r"])


@pytest.mark.parametrize("mark", [{"schema": "prismaquant.pact_frontier.v2"}, {"selection_status": "proposal"},
                                  {"research_only": True}, {"certifies_placement": False}])
def test_selection_refuses_proposals_at_each_entry(tmp_path, mark):
    row = dict(kl=.1, bpp=4, path="measured")
    for payload in (mark, [row | mark], [row | {"resolved_assignment_payload": {LAYER_CONFIG_META_KEY: mark}}]):
        for select in (selector.measured_rows, selector.select_frontier_point):
            with pytest.raises(ValueError, match="require served validation"):
                select(payload)
    file = pin(tmp_path, "validation", mark | {"results": [row]})
    with pytest.raises(ValueError, match="require served validation"):
        selector.main(["--validation-json", str(file.path), "--output-summary", "s", "--output-layer-config", "l",
                       "--output-assignment", "a"])
    source = pin(tmp_path, "candidate", {"assignment": {"a": "BF16"}, LAYER_CONFIG_META_KEY: {"research_only": False}} | mark)
    clean = pin(tmp_path, "clean", {"a": "BF16"})
    for base, candidate in ((clean, source), (source, clean)):
        _, candidates = validator._validation_assignments(base.path, [str(candidate.path)])
        (_, measured), = candidates
        with pytest.raises(ValueError, match="require served validation"):
            selector.select_frontier_point([measured | {"path": str(tmp_path / "absent"), "kl_mean": .1, "bpp": 4}])


def select_measured_row(root, row):
    kl = validator._kl_repeat_summary([.1], ucb_z=0, kl_per_sample_repeats=[[.1]], nll_per_sample_repeats=[[1.]])
    entries = row["assignment_entries"]
    bpp = dict(bpp=4, scope="body_assignment_tensor_payload", quantizable_entries=entries, excluded_entries=0, quantizable_params=entries * CELLS)
    measured = validator._measured_assignment_row(
        row, kl, bpp, kl_scope="full_sequence", mode="hooks", replay_runs=[{"repeat": 0}],
        read_gb_per_token={"value": None, "source": None, "reason": "fixture has no model"},
    )
    scope = "full_sequence"
    evidence = dict(kl_scope=scope, draw_digest="a"*32, cache_sha256="c"*64, render_files=[],
                    source_binding={"checkpoint": "synthetic"})
    resolved = dict(measured["resolved_assignment_payload"], measurement_inputs=evidence)
    measured.update(resolved_assignment_payload=resolved,
                    resolved_assignment_payload_sha256=DIRECT_UTF8_STRICT.sha256(resolved))
    validation = pin(root, "validation", dict(results=[measured], calibration=dict(
        kl_scope=scope, calib_hash=evidence["draw_digest"])))
    return selector.main(["--validation-json", str(validation.path), "--mode", "best-kl",
                          "--output-layer-config", str(root / "selected.json"), "--output-summary", str(root / "summary.json"),
                          "--output-assignment", str(root / "assignment.json")])


@pytest.mark.parametrize("kind", ["sidecar", "replay"])
def test_selector_refuses_measured_v2_assignment_before_and_after_source_removal(menu, kind):
    doc, path, directory, argv = run_cli(menu)
    if kind == "sidecar":
        source, = directory.iterdir()
        with pytest.raises(frontier.PrefillFrontierError, match="v1 baseline shape table"):
            frontier.load_pact_baseline(source, source.stem, table_identity={}, scope={}, regime_m=1,
                                        tensor_parallel=1, serving_scope={})
    else:
        source = menu.root / "replay.json"
        assert pact_v2_cli.replay_main(["--frontier", str(path), "--layer-config", str(source), "--", *argv]) == 0
    original = source.read_bytes()

    def measure():
        assignment, row = validator._resolved_assignment_row(kind, str(source), {}, ())
        assert assignment == doc["points"][0]["assignment"]
        return row

    published = measure()
    payload = json.loads(original)
    budget = whole_artifact_budget_stamp(budget_bytes=1000, selection_tensor_payload_bytes=800,
                                         selection_non_tensor_reserve_bytes=100, selection_assignment=doc["points"][0]["assignment"])
    # The validator writes the row bound only when the allocator supplies a budget.
    payload[LAYER_CONFIG_META_KEY]["whole_artifact_budget"] = budget
    source.write_bytes(DIRECT_ASCII_STRICT.encoded(payload))
    bounded = measure()
    assert bounded["whole_artifact_upper_bound_bytes"] == 900
    standing, = bounded["resolved_assignment_payload"]["source_standing"]
    assert standing.items() >= {"research_only": True, "certifies_placement": False, "selection_status": "proposal"}.items()
    payload[LAYER_CONFIG_META_KEY] = {"whole_artifact_budget": budget}
    source.write_bytes(DIRECT_ASCII_STRICT.encoded(payload))
    historical = measure()
    assert historical["whole_artifact_upper_bound_bytes"] == 900

    source.write_bytes(original)
    for row in (published, bounded, historical):
        with pytest.raises(ValueError, match="require served validation"):
            select_measured_row(menu.root, row)
    source.unlink()
    for row in (published, bounded):
        with pytest.raises(ValueError, match="require served validation"):
            select_measured_row(menu.root, row)
    destination = menu.root / "selected.json"
    assert not destination.exists()
    destination.write_bytes(original)
    with pytest.raises(ValueError, match="require served validation"):
        select_measured_row(menu.root, historical)
    assert destination.read_bytes() == original and not (menu.root / "assignment.json").exists()


def test_resolved_assignment_replays_without_source_recipe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path("legacy.json")
    source.write_text(json.dumps({"assignment": {"β": "nvfp4"}, LAYER_CONFIG_META_KEY: {"run": "legacy"}}))
    _, row = validator._resolved_assignment_row("legacy", str(source), {"a": "BF16"}, ())
    expected = ('{"assignment":{"a":"BF16","β":"NVFP4"},"assignment_sha256":"'
                '2297e049855adefa8f8b6a972f11ab17e0e60aae4d83d258779b02c058609188",'
                '"schema":"prismaquant.validated_resolved_assignment.v2","source_path":"legacy.json"}').encode()
    assert DIRECT_UTF8_STRICT.encoded(row["resolved_assignment_payload"]) == expected
    assert row["resolved_assignment_payload_sha256"] == bytes_sha256hex(expected)
    source.unlink()
    assert select_measured_row(tmp_path, row) == 0
    assert load_assignment(tmp_path / "selected.json") == {"a": "BF16", "β": "NVFP4"}


def offline_optimum(case, objective, spec, caps):
    pins = case.inputs()
    cache = ReplayBindingCache(pins["receipt"], pins["schedule"], pin(case.root, "scope", case.wire["scope"]))
    problem = cache.bind(spec, caps, objective, False, None).problem
    result = solve_pact_v2(problem, goal="optimum", limits=Limits())
    assert result.status == "complete"
    point, = result.points
    return point


def test_lfm_dense_and_routed_choices_follow_raw_sensitivity(tmp_path):
    """Use LFM's recorded losses, shapes and tensor bytes. Give each option the same test duration."""
    dense = "model.layers.2.self_attn.out_proj"
    routed = "model.layers.18.feed_forward.experts.0.w2"
    units = json.loads((Path(__file__).parent / "fixtures/lfm_quality_endpoint.json").read_bytes())["units"]
    dense_rows = {c["fmt"]: c
                  for u in units if u["name"] == dense for c in u["candidates"]}
    stack = json.loads((Path(__file__).parent / "fixtures/stack_lfm_layer18.json").read_bytes())
    expert_rows = {c["format_name"]: c for c in stack["member_anchors"][routed]}
    geom = stack["packed_probe_rows"]["model.layers.18.feed_forward.experts.down_proj"]
    wire = receipt_fixture(tmp_path)
    wire["scope"].update(structure="routed_moe", routing_trace_sha256="8"*64, routing_histogram={"0": 1})
    blocks, backings = [], []
    for member, structure, shape, rows, loss_key, choices in (
        (dense, "dense", (2048, 2048), dense_rows, "predicted_dloss", [(BF+"_R896", BF, 896), ("BF16", "stock", 1)]),
        (routed, "routed_moe", (geom["out_features"], geom["in_features"]), expert_rows, "dloss",
         [(BF+"_R256", BF, 256), (BF+"_R1142", BF, 1142)]),
    ):
        options = []
        for fmt, family, rung in choices:
            key = member + "/" + fmt
            op = op_row(family, member, ("out",), (rung,))
            register(wire, key, op | dict(role_rows=[shape[0]], columns=shape[1], structure=structure))
            row = rows[fmt]
            size = row["memory_bytes"]
            backings.append(dict(rank=0, backing=key, byte_count=size,
                                 owners=[dict(operator=key, module=member, tensor="weight")]))
            options.append(BlockOption({member: fmt}, row[loss_key], size, {P: 1},
                                       (OperatorUse(key, member, (member,)),), (size,), (0,), (0,)))
        blocks.append(tuple(options))
    scope = wire["scope"]
    census = pin(tmp_path, "census", dict(scope_sha256=ComminglingScope.parse(scope).digest(),
                 modules={k: op["modules"] for k, op in scope["operators"].items()}, backings=backings))
    wire["evidence"]["resident_tensors"] = dict(path=census.path.name, sha256=census.sha256,
                                                 byte_count=census.path.stat().st_size)
    wire.update(inventory_basis="resident_tensors", resident_inventory=[b | {"evidence": "resident_tensors"} for b in backings])
    edge = TraceEdge("attention->expert", 0, 1)
    for left in (BF, "stock"):
        wire["boundary_rows"].append(dict(phase=P, edge=edge.edge_id, left=[left+"/kernel", P+"/decoder"],
                                          right=[BF+"/kernel", P+"/decoder"], price=price(0)))
        wire["checkpoint_rows"].append(dict(phase=P, active_set=sorted({left, BF}), price=price(0)))
    case = one_block(tmp_path, wire, blocks[0][0], blocks=tuple(blocks), edges={P: (edge,)}, byte_scope="tensor_payload")
    cap = blocks[0][1].wire_bytes + blocks[1][0].wire_bytes
    options = dict(objective="prefill_ms", spec=prefill_workload(2048), caps=replace(WIDE, wire=cap, resident=None, latency_ms=2))
    point = offline_optimum(case, **options)
    assert dict(point.assignment) == {dense: "BF16", routed: BF+"_R256"}
    # Exchange only the two loss curves. Keep names, structures, bytes, and the receipt fixed.
    case.schedule = replace(case.schedule, blocks=tuple(tuple(replace(o, loss=other.loss) for o, other in zip(a, b))
                                                        for a, b in zip(blocks, reversed(blocks))))
    swapped = offline_optimum(case, **options)
    assert dict(swapped.assignment) == {dense: BF+"_R896", routed: BF+"_R1142"}


def test_gate_crossover_binds_decoded_fp8_bytes(tmp_path):
    """Price two synthetic options at equal loss. Only FP8 owns a decoded copy."""
    member = "model.layers.0.mlp.gate_proj"
    wire = receipt_fixture(tmp_path)
    options, formats = [], {}
    for label, family, rung, size, decode, prefill in (
        ("T4", FP4, 896, 1_491_632, ".025", ".21"),
        ("T8", FP8, 1024, 1_596_062, ".040", ".12"),
    ):
        fmt = formats[label] = f"{family}_R{rung}"
        op = op_row(family, member, ("gate_proj",), (rung,))
        register(wire, label, op | dict(columns=1024, role_rows=[3072]))
        options.append(BlockOption({member: fmt}, 0, size, {D: decode, P: prefill},
                                   (OperatorUse(label, member, (member,)),), None, (0,), (0,),
                                   non_decoded_resident=(size,)))
        wire["checkpoint_rows"].extend(dict(phase=p, active_set=[family], price=price(0)) for p in (D, P))
    case = one_block(tmp_path, wire, options[0], blocks=(tuple(options),))
    for objective, spec, latency, resident, winner, charged in (
        ("decode_ms", decode_workload(), ".03", 6_000_000, "T4", 1_491_632),
        ("prefill_ms", prefill_workload(2048), ".13", 6_000_000, "T8", 1_596_062 + 3072 * (1024 + 4)),
        ("prefill_ms", prefill_workload(2048), ".23", 1_600_000, "T4", 1_491_632),
    ):
        caps = replace(WIDE, wire=1_600_000, resident=(resident,), latency_ms=latency)
        point = offline_optimum(case, objective, spec, caps)
        assert dict(point.assignment) == {member: formats[winner]}
        assert point.totals.resident_by_rank == (charged,)


@pytest.mark.parametrize("root_val", ([], None))
def test_cli_exits_2_on_non_object_physical_schedule_root(menu, capsys, root_val):
    _, argv = cli_inputs(menu)
    bad = pin(menu.root, f"bad_schedule_{type(root_val).__name__}", root_val)
    idx = argv.index("--pact-physical-schedule")
    argv[idx + 1] = str(bad.path)
    argv[idx + 3] = bad.sha256
    out = menu.root / f"out_{type(root_val).__name__}.json"
    with pytest.raises(SystemExit) as exc:
        pact_v2_cli.main(["--output", str(out), *argv])
    assert exc.value.code == 2 and "PQX schedule must be a JSON object" in capsys.readouterr().err and not out.exists()


def test_balanced_workload_spec():
    from prismaquant.pact_v2_binder import balanced_workload_spec

    spec = balanced_workload_spec(1, 128, decode_weight=2, prefill_weight=3, unit="token")
    assert asdict(spec) == dict(unit="token", denominator=5, phases=((1, 2), (128, 3)), decode_only=False)
    for change in (dict(decode_m=True), dict(prefill_m=1), dict(prefill_m=0), dict(decode_weight=1.5),
                   dict(prefill_weight=0), dict(decode_weight=-1), dict(unit="bad")):
        with pytest.raises(ValueError):
            balanced_workload_spec(**(dict(decode_m=1, prefill_m=2) | change))


def test_balanced_cli_solve_and_replay(menu, capsys):
    from prismaquant.pact_v2_binder import BalancedSelectionPolicy, balanced_workload_spec

    inputs, argv = cli_inputs(menu, goal="frontier", spec=balanced_workload_spec(1, 2048), objective="workload_ms")
    output = menu.root / "frontier.json"
    proposal = menu.root / "proposal.json"
    flags = ["--pact-balanced-latency-weight", "3", "--pact-max-latency-rel", "1", "--pact-max-loss-rel", "2"]
    own = ["--output", str(output)]
    replay = ["--frontier", str(output), "--layer-config", str(proposal)]
    assert pact_v2_cli.main(own + argv + flags) == 0
    balanced = solve_and_publish_v2(**inputs, balanced_selection=BalancedSelectionPolicy(1, 3, 2, 1))
    assert output.read_bytes() == DIRECT_ASCII_STRICT.encoded(balanced)
    selection = balanced["latency_selection"]
    assert (selection["rule"], selection["loss_weight"], selection["latency_weight"]) == (
        "balanced_workload_loss_v1", "1/4", "3/4")
    points = {p["point_id"]: p for p in balanced["points"]}
    chosen = points[balanced["selected_point_id"]]
    assert selection["selected_point_id"] == chosen["point_id"]
    for anchor, prefix in (("pure_loss_point_id", "delta_"), ("pure_latency_point_id", "delta_vs_fastest_")):
        for key in ("loss", "workload_ticks", "wire_bytes"):
            assert selection[prefix + key] == chosen[key] - points[selection[anchor]][key]
    assert pact_v2_cli.replay_main(replay + argv + flags) == 0
    assert load_assignment(proposal) == chosen["assignment"]
    proposal.unlink()
    for changes in (dict(latency_selection=selection | {"loss_weight": "1/3"}),
                    dict(selected_point_id=next(pid for pid in points if pid != chosen["point_id"]))):
        output.write_bytes(DIRECT_ASCII_STRICT.encoded(balanced | changes))
        with pytest.raises(SystemExit):
            pact_v2_cli.replay_main(replay + argv + flags)
        assert "frontier replay differs" in capsys.readouterr().err and not proposal.exists()
    for bad in (["--pact-max-latency-rel", "0"], ["--pact-balanced-loss-weight", "0"],
                ["--pact-balanced-latency-weight", "-1"], ["--pact-balanced-loss-weight", "2", "--pact-goal", "optimum"]):
        with pytest.raises(SystemExit):
            pact_v2_cli.main(own + argv + bad)
    for tolerance in ({"max_loss_rel": 0}, {"caps": replace(inputs["caps"], max_loss_rel=0)}):
        with pytest.raises(ValueError, match="separate max_loss_rel"):
            solve_and_publish_v2(**(inputs | tolerance), balanced_selection=BalancedSelectionPolicy())
    assert pact_v2_cli.main(own + argv) == 0
    legacy = balanced.copy()
    del legacy["latency_selection"]
    legacy["selected_point_id"] = None
    assert output.read_bytes() == DIRECT_ASCII_STRICT.encoded(legacy)


def test_balanced_requires_positive_active_timings(menu):
    from prismaquant.pact_v2_binder import BalancedSelectionPolicy

    inputs, _ = cli_inputs(menu, goal="frontier")
    schedule = inputs["schedule"].read_json()
    schedule["blocks"][0][0]["phase_ms"]["1"] = 0
    with pytest.raises(ValueError, match="positive active phase timings"):
        solve_and_publish_v2(**(inputs | {"schedule": pin(menu.root, "zero", schedule)}),
                             balanced_selection=BalancedSelectionPolicy())
