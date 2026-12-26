"""Explicit time-constrained PACT selection; CPU fixture prices only."""
import itertools
import json
import math
import pickle
from dataclasses import asdict, replace
from functools import partial
from types import SimpleNamespace

import pytest

from prismaquant import allocator, format_registry as fr, lane_eligibility as lane, prefill_frontier
from prismaquant import shape_runtime_prices as prices
from prismaquant.activation_operators import resolve_activation_contract
from prismaquant.digests import bytes_sha256hex
from prismaquant.joint_aura import activation_identity
from prismaquant.layer_config import LAYER_CONFIG_META_KEY, load_assignment
from prismaquant.measured_runtime_prices import OperatorMeasurement
from tests.joint_aura_diagnostics_fixtures import _rebuild, _row


SLOW, MID, FAST = "PQ_BF16_R1536", "PQ_FP8_R1024", "PQ_FP4_R896"
TIMES = {SLOW: 12., MID: 8., FAST: 4.}
UNIT_BYTES = {SLOW: 49152, MID: 32768, FAST: 28672}  # 256 x 256 weights at 6, 4 and 3.5 bits
M = 2048


@pytest.fixture(autouse=True)
def checker_native_fixture(tmp_path, monkeypatch):
    """Supply a synthetic dense lane and verified CPU samples to the real table reader."""
    scope = prices.ShapeTableScope("c"*64, "e"*40, "fixture@sha256:" + "1"*64, 1, "sm_121", "resident", "eager")
    context = prices.ShapeRuntimeContext(**asdict(scope), batch_size=1, regimes=(M,))
    formats, cells, rows, receipts = {}, [], [], {}
    for fmt, ms in TIMES.items():
        family, rate = fmt.rsplit("_R", 1)
        rung = int(rate)
        launch = prices.KernelLane("fixture::dense", family)
        activation = resolve_activation_contract(family)
        cells.append(lane.EligibilityCell(
            family, scope.platform, family, "dense", "batch", "native", "device_qualified",
            is_trellis=True, rungs_q256=(rung,), runtime_image=scope.runtime_image_digest,
            residency_modes=("resident",), execution_modes=("eager",), runtime_commit=scope.runtime_commit,
            executes=(launch.as_pair(),), activation_contract=activation, legacy_activation_contract=activation))
        formats[family] = dict(name_pattern=family + "_R{k}", kind=lane.FORMAT_KIND_TCQ_TRELLIS,
                               reader_rate_range_q256=[rung, rung])
        key = prices.ShapeKey("dense", "256x256", family, rung, M)
        samples = (ms, ms * 1.01, ms * .99)
        receipt = tmp_path / (family + ".json")
        raw = json.dumps([fmt, samples]).encode()
        receipt.write_bytes(raw)
        receipts[raw] = dict(context=context, lane=launch, **asdict(key), samples_ms=samples, warmup_iterations=3)
        measurement = OperatorMeasurement("cuda_events", samples, 3, receipt.name, bytes_sha256hex(raw))
        rows.append(prices.ShapeRow(key, launch, measurement))
        # Only this synthetic producer supplies these three rates and writes a projection name per unit.
        spec = fr.get_format(fmt)
        bits = partial(spec.bits_for_shape)
        bits.unit_name_bytes = lambda name, shape: len(name.rsplit(".", 1)[-1].encode())
        producer = replace(spec, producer_eligible=True, bits_for_shape_fn=bits, autoround_config=lambda fmt=fmt: fmt)
        monkeypatch.setitem(fr.REGISTRY, fmt, producer)

    eligibility = lane.EligibilityTable(True, "fixture", scope.runtime_commit, scope.contract_sha256,
                                        regimes=("batch",), cells=tuple(cells))
    table = prices.ShapeRuntimeTable("fixture", context, tuple(rows))
    (tmp_path / "shape.json").write_text(json.dumps(table.as_dict()))
    monkeypatch.setattr(prices, "load_shape_table", partial(prices.load_shape_table, verify_receipt=receipts.get))

    class FixtureLane(allocator._StockAllocationLane):
        @staticmethod
        def allocation_shape_price_scope(target, *, tensor_parallel):
            assert tensor_parallel == scope.tensor_parallel
            return scope, eligibility, formats

        @staticmethod
        def allocation_unit_context(target, unit, profile):
            return SimpleNamespace(structure="dense")

        @staticmethod
        def allocation_scope_meta(target, contexts, *, tp_degree=1):
            return {"serving_scope": dict(platform=scope.platform, tp_degree=tp_degree)}

    monkeypatch.setattr(allocator, "_allocation_lane", lambda: FixtureLane)


def _cost(name, fmt, loss):
    def bind(operator):
        operator.update(format=fmt, activation=activation_identity(fr.get_format(fmt), {name: 448. * 6 / 37.5}, name))
        for key in ("source_weight", "rendered_weight"):
            operator[key].update(shape=[256, 256], logical_bytes=256 * 256 * 4)
        operator["rendered_weight"]["content_sha256"] = bytes_sha256hex(fmt.encode())

    return _rebuild(_row(name, [math.sqrt(2 * loss)] * 3, fmt="BF16"), operator_change=bind)


def _unsupported_fixture(tmp_path, *, units=("model.layers.0.mlp.down_proj",)):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"])))
    stats = {n: dict(h_trace=1., n_params=256**2, in_features=256, out_features=256,
                     router_path=None, expert_id=None) for n in units}
    costs = {n: {f: _cost(n, f, loss) for f, loss in ((SLOW, 0), (MID, 4), (FAST, 5))} for n in units}
    probe, cost, table = (tmp_path / name for name in ("probe.pkl", "costs.pkl", "shape.json"))
    probe.write_bytes(pickle.dumps(dict(stats=stats, meta=dict(model=None))))
    provenance = dict(cost_mode="aura", joint_activation=True, cost_currency="joint_aura_predicted_dloss")
    cost.write_bytes(pickle.dumps(dict(costs=costs, meta=dict(formats=list(TIMES)), provenance=provenance)))
    argv = ["--probe", str(probe), "--costs", str(cost), "--formats", ",".join(TIMES), "--target-bits", "16",
            "--model-override", str(model), "--target-profile", "research", "--pact-shape-table", str(table),
            "--pareto-csv", str(tmp_path / "pareto.csv"), "--pareto-targets", "16",
            "--pact-regime", str(M), "--pact-tensor-parallel", "1", "--layer-config", str(tmp_path / "layer.json")]
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(dict.fromkeys(units, MID)))
    return SimpleNamespace(argv=argv, dense=units[0], table_path=table), baseline


def _replay(frontier, digest, output):
    return prefill_frontier.main(["replay", "--frontier", str(frontier),
                                  "--assignment-sha256", digest, "--layer-config", str(output)])


def _whole_artifact_card(tmp_path, case):
    import torch
    from safetensors.torch import save_file
    from prismaquant.footprint import GB

    save_file({case.dense + ".weight": torch.zeros(256, 256, dtype=torch.bfloat16),
               "model.norm.weight": torch.zeros(64, dtype=torch.bfloat16)}, tmp_path / "model/model.safetensors")
    floor, names, reserve = 128, len("down_proj"), 1000
    disk_gb = repr((floor + names + UNIT_BYTES[MID] + reserve + 500) / GB)
    card = math.floor(float(disk_gb) * GB)
    assert floor + names + UNIT_BYTES[MID] + reserve <= card < floor + names + UNIT_BYTES[SLOW] + reserve
    return SimpleNamespace(floor=floor, names=names, reserve=reserve, disk_gb=disk_gb, card=card)


def test_actual_pact_constrained_entry_recovers_unsupported_optimum(tmp_path):
    case, baseline = _unsupported_fixture(tmp_path)
    # Existing hull correctly omits the unsupported middle option.
    path = tmp_path / "hull.json"
    assert prefill_frontier.main(["--output", str(path), "--bootstrap-draws", "20", "--", *case.argv]) == 0
    hull = json.loads(path.read_bytes())
    assert [load_assignment(v["assignment_path"])[case.dense] for v in hull["vertices"]] == [
        SLOW, FAST,
    ]
    output = tmp_path / "constrained.json"
    assert prefill_frontier.main([
        "--output", str(output), "--bootstrap-draws", "20", "--", *case.argv,
        "--pact-selection-mode", "constrained", "--pact-baseline-assignment", str(baseline),
        "--pact-baseline-sha256", bytes_sha256hex(baseline.read_bytes()),
    ]) == 0
    document = json.loads(output.read_text())
    assert document["candidate_generator"] == "exact_runtime_frontier_constrained"
    selected = document["points"][0]
    assert load_assignment(selected["assignment_path"]) == {case.dense: MID}
    # Squaring the signed projection gives this exact binary64 cost.
    assert selected["predicted_dloss"] == 4.000000000000001
    assert selected["operator_sum_ms"] == 8.0
    assert "finding_probe" not in selected


def _constrained(case, baseline, output, *extra):
    assert prefill_frontier.main([
        "--output", str(output), "--bootstrap-draws", "20", "--", *case.argv,
        "--pact-selection-mode", "constrained", "--pact-baseline-assignment", str(baseline),
        "--pact-baseline-sha256", bytes_sha256hex(baseline.read_bytes()), *extra,
    ]) == 0
    return json.loads(output.read_text())


def test_unsupported_selected_choice_replays_without_affine_weights(tmp_path):
    case, baseline = _unsupported_fixture(tmp_path)
    frontier = tmp_path / "constrained.json"
    document = _constrained(case, baseline, frontier)
    output = tmp_path / "replayed.json"
    assert _replay(frontier, document["selected_assignment_sha256"], output) == 0
    assert load_assignment(output) == {case.dense: MID}
    meta = json.loads(output.read_text())[LAYER_CONFIG_META_KEY]
    stamp = meta["prefill_frontier_replay"]
    assert "probe_weights" not in stamp
    assert stamp["candidate_generator"] == prefill_frontier.CONSTRAINED_GENERATOR
    assert stamp["baseline"]["file_sha256"] == bytes_sha256hex(baseline.read_bytes())
    assert stamp["constraints"]["max_prefill_ms"] == 8.0
    assert meta["research_only"] is True and meta["certifies_placement"] is False


def test_report_ceiling_does_not_change_the_baseline_constraint(tmp_path):
    case, baseline = _unsupported_fixture(tmp_path)
    document = _constrained(case, baseline, tmp_path / "constrained.json",
                            "--pact-time-ceiling-ms", "1")
    assert document["points"][0]["within_time_ceiling"] is False
    assert document["constraints"]["max_prefill_ms"] == 8.0
    assert load_assignment(document["points"][0]["assignment_path"])[case.dense] == MID


def test_real_entry_matches_independent_exhaustive_tiny_optimum(tmp_path):
    units = tuple(f"model.layers.{i}.mlp.down_proj" for i in range(3))
    case, baseline = _unsupported_fixture(tmp_path, units=units)
    document = _constrained(case, baseline, tmp_path / "constrained.json")
    losses = {SLOW: 0.0, MID: 4.000000000000001, FAST: 5.000000000000001}
    options = []
    for formats in itertools.product(losses, repeat=3):
        byte_count = sum(UNIT_BYTES[fmt] for fmt in formats)
        milliseconds = sum(TIMES[fmt] for fmt in formats)
        if byte_count <= document["constraints"]["max_memory_bytes"] and milliseconds <= 24:
            options.append((sum(losses[fmt] for fmt in formats), byte_count,
                            milliseconds, formats))
    expected = min(options)
    chosen = load_assignment(document["points"][0]["assignment_path"])
    assert tuple(chosen[unit] for unit in sorted(units)) == expected[3]
    point = document["points"][0]
    assert (point["predicted_dloss"], point["candidate_bytes"], point["operator_sum_ms"]) == expected[:3]


def test_whole_artifact_bytes_bind_inside_search_and_replay(tmp_path):
    case, baseline = _unsupported_fixture(tmp_path)
    baseline.write_text(json.dumps({case.dense:SLOW}))
    card = _whole_artifact_card(tmp_path, case)
    frontier = tmp_path / "constrained.json"
    document = _constrained(case, baseline, frontier,
                            "--target-disk-gb", card.disk_gb,
                            "--artifact-overhead-reserve-bytes", str(card.reserve))
    assert document["max_memory_bytes"] == card.card-card.reserve-card.floor-card.names
    assert load_assignment(document["points"][0]["assignment_path"])[case.dense] == MID
    assert document["points"][0]["whole_artifact_upper_bound_bytes"] == (
        card.floor + card.names + UNIT_BYTES[MID] + card.reserve)
    output = tmp_path / "replayed.json"
    assert _replay(frontier, document["selected_assignment_sha256"], output) == 0
    budget = json.loads(output.read_text())[LAYER_CONFIG_META_KEY]["whole_artifact_budget"]
    assert budget["budget_bytes"] == card.card
    assert budget["selection_non_tensor_reserve_bytes"] == card.reserve


@pytest.mark.parametrize("mutation,diagnostic", [
    ("missing", "canonical roster"), ("extra", "canonical roster"),
    ("unpriced", "uniquely priced"), ("alias", "duplicate canonical"),
    ("serving_scope", "serving scope"), ("null_scope", "serving scope"),
    ("null_replay", "replay must be an object"), ("replay_m", "regime_m"),
    ("replay_table", "table_identity"), ("replay_tp", "tensor_parallel"),
    ("replay_tp_boolean", "tensor_parallel"), ("replay_scope", "scope"),
])
def test_baseline_population_and_declared_context_refuse(tmp_path, mutation, diagnostic):
    case, baseline = _unsupported_fixture(tmp_path)
    payload = json.loads(baseline.read_text())
    if mutation == "missing":payload.clear()
    elif mutation == "extra":payload["foreign.unit"] = "BF16"
    elif mutation == "unpriced":payload[case.dense] = "NVFP4"
    elif mutation == "alias":payload[case.dense+".weight"] = FAST
    elif mutation == "serving_scope":payload[LAYER_CONFIG_META_KEY] = {"serving_scope": {}}
    elif mutation == "null_scope":payload[LAYER_CONFIG_META_KEY] = {"serving_scope": None}
    elif mutation == "null_replay":payload[LAYER_CONFIG_META_KEY] = {"prefill_frontier_replay": None}
    else:
        key, value = {"replay_m": ("regime_m", M+1),
                      "replay_table": ("table_identity", {}),
                      "replay_tp": ("tensor_parallel", 2),
                      "replay_tp_boolean": ("tensor_parallel", True),
                      "replay_scope": ("scope", {})}[mutation]
        payload[LAYER_CONFIG_META_KEY] = {"prefill_frontier_replay": {key:value}}
    baseline.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=diagnostic):
        _constrained(case, baseline, tmp_path / "refused.json")
    assert not (tmp_path / "refused.json").exists()


def test_baseline_file_digest_refuses_before_runtime_search(tmp_path, monkeypatch):
    case, baseline = _unsupported_fixture(tmp_path)
    from prismaquant import allocator_solver
    monkeypatch.setattr(allocator_solver, "solve_runtime_frontier",
                        lambda *a, **k: pytest.fail("baseline digest was not checked before solving"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prefill_frontier.main([
            "--output", str(tmp_path / "refused.json"), "--", *case.argv,
            "--pact-selection-mode", "constrained", "--pact-baseline-assignment", str(baseline),
            "--pact-baseline-sha256", "a"*64,
        ])


def test_missing_baseline_time_row_refuses(tmp_path):
    case, baseline = _unsupported_fixture(tmp_path)
    table = json.loads(case.table_path.read_text())
    table["rows"] = [row for row in table["rows"] if row["family"] != MID.rsplit("_R",1)[0]]
    case.table_path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="uniquely priced"):
        _constrained(case, baseline, tmp_path / "refused.json")


@pytest.mark.parametrize("flag,diagnostic", [
    ("--pact-max-states", "max_states=1"),
    ("--pact-max-transitions", "max_transitions=1"),
])
def test_constrained_limits_refuse_without_partial_publication(tmp_path, flag, diagnostic):
    case, baseline = _unsupported_fixture(tmp_path)
    with pytest.raises(ValueError, match=diagnostic):
        _constrained(case, baseline, tmp_path / "refused.json", flag, "1")
    assert not (tmp_path / "refused.json").exists()
    assert not (tmp_path / "refused.json.assignments").exists()


@pytest.mark.parametrize("change", ["baseline_file", "bound", "generator", "assignment", "mode",
                                    "time", "loss", "bytes", "top_bound", "semantics", "whole_budget",
                                    "bytes_float", "point_boolean", "baseline_tp_boolean"])
def test_constrained_replay_binding_refuses_before_write(tmp_path, change):
    case, baseline = _unsupported_fixture(tmp_path)
    frontier = tmp_path / "constrained.json"
    doc = _constrained(case, baseline, frontier)
    if change == "baseline_file":baseline.write_text(json.dumps({case.dense:FAST}))
    elif change == "bound":doc["constraints"]["max_prefill_ms"] = 12.0
    elif change == "generator":doc["candidate_generator"] = "invented"
    elif change == "assignment":doc["selected_assignment_sha256"] = "a"*64
    elif change in ("time", "loss", "bytes"):
        key = {"time":"operator_sum_ms", "loss":"predicted_dloss", "bytes":"candidate_bytes"}[change]
        doc["points"][0][key] += 1
    elif change == "top_bound":doc["max_memory_bytes"] += 1
    elif change == "semantics":doc["numeric_semantics"] = "exact rational objective"
    elif change == "whole_budget":doc["whole_artifact_budget"] = {"budget_bytes":1}
    elif change == "bytes_float":
        doc["points"][0]["candidate_bytes"] = float(doc["points"][0]["candidate_bytes"])
    elif change == "point_boolean":doc["points"][0]["point"] = False
    elif change == "baseline_tp_boolean":doc["baseline"]["tensor_parallel"] = True
    else:
        i = doc["provenance"]["allocator_argv"].index("--pact-selection-mode")
        doc["provenance"]["allocator_argv"][i+1] = "hull"
    frontier.write_text(json.dumps(doc))
    output = tmp_path / "must-not-write.json"
    with pytest.raises(SystemExit) as refused:
        _replay(frontier, doc["points"][0]["assignment_sha256"], output)
    assert refused.value.code == 2
    assert not output.exists()


def test_existing_complete_layer_config_is_a_baseline_without_hull_membership(tmp_path):
    case, baseline = _unsupported_fixture(tmp_path)
    frontier = tmp_path / "first.json"
    doc = _constrained(case, baseline, frontier)
    recipe = tmp_path / "layer_config.json"
    assert _replay(frontier, doc["selected_assignment_sha256"], recipe) == 0
    second = _constrained(case, recipe, tmp_path / "second.json")
    assert second["baseline"]["file_sha256"] == bytes_sha256hex(recipe.read_bytes())
    assert second["baseline"]["assignment_sha256"] == doc["selected_assignment_sha256"]
    assert second["constraints"]["max_prefill_ms"] == 8.0


def test_declared_matching_baseline_replay_scope_is_accepted(tmp_path):
    case, baseline = _unsupported_fixture(tmp_path)
    first = _constrained(case, baseline, tmp_path / "first.json")
    payload = json.loads(baseline.read_text())
    payload[LAYER_CONFIG_META_KEY] = {"prefill_frontier_replay": {"scope":first["scope"]}}
    baseline.write_text(json.dumps(payload))
    second = _constrained(case, baseline, tmp_path / "second.json")
    assert second["constraints"]["max_prefill_ms"] == 8.0


def test_infeasible_bytes_and_time_publish_no_assignment(tmp_path):
    case, baseline = _unsupported_fixture(tmp_path)
    baseline.write_text(json.dumps({case.dense:FAST}))
    with pytest.raises(ValueError, match="no feasible assignment"):
        _constrained(case, baseline, tmp_path / "refused.json", "--target-bits", "1")
    assert not (tmp_path / "refused.json").exists()
    assert not (tmp_path / "refused.json.assignments").exists()
