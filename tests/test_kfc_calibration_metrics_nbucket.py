"""EXL3-KFC calibration and allocation contracts. One CPU and at most 2 GiB per test."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tessera.fused_frame import pack_fused
from tessera.serving.dispatch_spec import routed_class_launch_pair

from prismaquant import on_policy_sampling, on_policy_traces as traces, pact_campaign_gold as gold
from prismaquant.activation_operators import resolve_activation_contract
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_campaign_io import campaign_json, read_pin
from prismaquant.pact_expert_classes import RoutedStorage, partition_experts
from prismaquant.pact_routed_tiered_dp import TieredDPConfig, default_target_rungs, solve_tiered_frontier, solve_tiered_per_expert_dp
from prismaquant.pact_v2_mixed_domain import compose_spec_menus, mixed_spec_from_json
from tests.pact_mixed_fixtures import backing, controls, routed_size, seal, setup_scope, trial
from tests.pact_timing_fixtures import held_out_capture, pin_timing_capture, routed_control_capture
from tests.pact_v2_fixtures import BF, D
from tests.test_v91_zero_wire_uplifts import LongPromptModel, _model_dir

KFC = (512, 640, 768, 896, 1024, 1280)
EIGHT = (512, 640, 768, 896, 1024, 1152, 1280, 1408)


@pytest.mark.parametrize("preset,rows", [("unpacked-4k", 128), ("unpacked-4k-1m", 256),
                                        ("unpacked-4k-2m", 512), ("unpacked-4k-4m", 1024)])
def test_preset_checks_retained_calibration_before_publication(tmp_path, monkeypatch, preset, rows):
    model = LongPromptModel(_model_dir(tmp_path))
    monkeypatch.setattr(on_policy_sampling, "HfModel", lambda *a, **kw: model)
    out = tmp_path / "pair"
    args = ["generate", "--model", "model", "--preset", preset, "--out", str(out)]
    for flags in (["--target-tokens", str(rows * 4096 - 1)], ["--seq-len", "5000", "--max-new-tokens", "5000"],
                  ["--seq-len", "4095"], ["--max-new-tokens", "4095"], ["--packing", "packed"]):
        with pytest.raises(ValueError, match=f"--preset {preset}"):
            traces.main([*args, *flags])
    assert traces.main(args) == 0
    cal, held = traces.verify_published_traces(out)
    assert (cal["packing"], cal["seq_len"], cal["rows"], cal["sampling"]["max_new_tokens"]) == ("unpacked", 4096, rows, 4096)
    assert (held["packing"], held["seq_len"], held["rows"]) == ("unpacked", 4096, 8)
    monkeypatch.setattr(traces, "generate_trace", lambda *a, **kw: SimpleNamespace(manifest=dict(cal, rows=rows - 1)))
    refused = tmp_path / "short"
    with pytest.raises(traces.TraceDisjointnessError, match=str(rows * 4096)):
        traces.main([*args[:-1], str(refused)])
    assert not refused.exists()


@pytest.mark.parametrize("policy,eps", [({}, None), (dict(moe_hessian_eps="default"), 0.1),
                                         (dict(moe_hessian_mode="routing_weighted_gate_up"), 0.1),
                                         (dict(moe_hessian_eps=0), 0)])
def test_fit_receipt_counts_routes_including_the_unvisited_expert(tmp_path, monkeypatch, policy, eps):
    from prismaquant import pact_campaign_hessian as stage
    from tests.test_pact_campaign_hessian import fit_fixture

    fit_fixture(tmp_path, monkeypatch, "zero", 2)
    spec = campaign_json((tmp_path / "spec.json").read_bytes()) | policy
    out = tmp_path / "capture"
    out.mkdir()
    with pytest.warns(UserWarning, match="moe_hessian_eps.*default") if eps is None else nullcontext():
        stage.capture_hessians(spec, tmp_path, out, final_output=out)
    receipt = campaign_json((out / "hessians.json").read_bytes())
    assert receipt["resolved_moe_hessian_eps"] == eps
    counts = read_pin(out, receipt["census"])["counts"]
    cold = "model.language_model.layers.0.mlp.experts.1."
    assert counts[cold + "down_proj"] == 0 and counts[cold + "gate_proj"] == (0 if eps is None else 6)
    layer = dict(visited_experts=1, total_experts=2, zero_visit_experts=1, min=0, p5=pytest.approx(0.3),
                 median=3., p95=pytest.approx(5.7), max=6)
    assert receipt["routed_expert_coverage"] == dict(
        layers={f"model.layers.{i}.mlp.experts": layer for i in (0, 1)},
        total=dict(visited_experts=2, total_experts=4, zero_visit_experts=2, min=0, p5=0., median=3., p95=6., max=6))
    identity = read_pin(out, receipt["capture_manifest"])["identity"]
    assert {"routed_expert_coverage", "resolved_moe_hessian_eps"}.isdisjoint(identity)
    assert ("moe_hessian_eps" in identity["calibration"]) == bool(policy)


def _probe(rows, dtype=torch.float32):
    return SimpleNamespace(rank=0, hidden=torch.tensor(rows, dtype=dtype), score_logits=lambda batch: (batch, len(batch)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_flips_use_shifted_targets_across_chunks_and_windows(tmp_path, dtype):
    # The student always picks token 1. The second flip clears 2 nats but has probability below 0.90.
    rows = [[gap, 0.] for gap in (3, 2.125, 2, 0.25, 0.5)] + [[0., 3.]] * 11 + [[3., 0.]] * 2
    path, tokens = tmp_path / "teacher.npy", [0] * 18
    teacher = gold.score_window(_probe(rows, dtype), tokens, path, None)
    assert not any("flip" in key or key == "target_count" for key in teacher)
    ref = dict(teacher["window"], path=path)
    if dtype == torch.float64:
        ref = dict(path=path, sha256=ref["sha256"])  # Legacy pin of FP64 log probabilities.
    def score(mask=None):
        return gold.score_window(_probe([[0., 1.]] * 18), tokens, None, ref, completion_mask=mask)
    plain = score()
    assert plain["target_count"] == 17 and plain["dispatch"] == [16, 1, 1]
    assert gold._flip_metrics([plain, plain]) == dict(flip_p90=2/17, flip_margin_0p25=5/17, flip_margin_2p0_count=6)
    first, second = score([True, False, False] + [True] * 15), score([False, True] + [False] * 16)
    for prefix, expected in (("completion", (1, 3, 1)), ("prompt", (1, 2, 2)), ("all_token", (2, 5, 3))):
        assert tuple(first[f"{prefix}_flip_{key}_count"] for key in ("p90", "margin_0p25", "margin_2p0")) == expected
    metrics = gold.completion_metrics([first, second, score([False] * 18)], student=True)
    assert metrics["completion_token_count"] == 16
    assert (metrics["flip_p90"], metrics["flip_margin_0p25"], metrics["flip_margin_2p0_count"]) == (2/16, 4/16, 2)
    assert type(metrics["flip_margin_2p0_count"]) is int


def test_single_token_vocabulary_never_flips(tmp_path):
    path = tmp_path / "teacher.npy"
    ref = gold.score_window(_probe([[1.], [0.]]), [0, 0], path, None)["window"]
    score = gold.score_window(_probe([[-3.], [9.]]), [0, 0], None, dict(ref, path=path))
    assert gold._flip_metrics([score]) == dict(flip_p90=0., flip_margin_0p25=0., flip_margin_2p0_count=0)


@pytest.mark.parametrize("tiers,winner,target", [(KFC, (*KFC, 512, 512), 768), (EIGHT, EIGHT, 960)])
def test_all_tiers_are_reachable_with_exact_integer_budgets(tiers, winner, target):
    cfg = TieredDPConfig(tiers)
    assert TieredDPConfig().tier_rungs == (512, 640, 768)
    # Each expert needs at least its specified rate to attain zero loss. The budget leaves no slack.
    costs = [[int(q < floor) for q in tiers] for floor in winner]
    optimum = solve_tiered_per_expert_dp([1]*8, costs, target, cfg)
    assert optimum.expert_rungs == winner and optimum.expected_loss == 0
    targets = default_target_rungs(tiers, 256)
    assert targets == tuple(sorted(set(targets))) and set(tiers[1:-1]) <= set(targets)
    assert tiers[0] < targets[0] < targets[-1] < tiers[-1] and len(targets) <= 16
    frontier = solve_tiered_frontier([1]*256, costs*32, config=cfg)
    assert tuple(r.target_q256 for r in frontier) == targets
    for result in frontier:
        assert set(result.expert_rungs) <= set(tiers) and sum(result.expert_rungs) == 256 * result.target_q256
        assert result.effective_avg_q256 == result.target_q256
    with pytest.raises(ValueError, match="exact slot"):
        solve_tiered_per_expert_dp([1]*8, costs, target + 1, cfg)


@pytest.mark.parametrize("classes", [5, 6])
def test_six_class_menu_needs_a_measured_six_class_lane(tmp_path, classes):
    module = "model.layers.0.mlp.experts"
    roles = tuple(f"{module}.{e}.{p}_proj" for e in range(8) for p in ("gate", "up", "down"))
    lane = routed_class_launch_pair("value")
    raw = setup_scope(tmp_path, module, roles, KFC, lane=routed_class_launch_pair("value", uniform=True), experts=8)
    flat = [q for q in (*KFC[:classes], *([512] * (8 - classes))) for _ in range(2)]
    deltas = controls(lane, [(q, 0) for q in KFC])
    model = dict(kind="routed_class_additive_v1", operator=f"768/{module}", phase=D, lane=lane,
                 predicate="executed_lane_and_routed_classes_v1", reference_q256=768, reference_ticks=100,
                 covered_w13_rungs=KFC, covered_w2_rungs=KFC, class_count_bounds=(classes, classes),
                 routing_histogram=tuple(range(1, 9)), w13_deltas=deltas, w2_deltas=deltas,
                 class_overhead_ticks=controls(lane, [(classes, 5)]), held_out=[trial(lane, flat, 105)], evidence="fit")
    model["held_out"][0]["aa_evidence"] = "fit"
    raw["fused_models"] = [model]
    capture = routed_control_capture(model["operator"], D, lane, 768, 100, [
        *((group, q, 100) for group in ("w13", "w2") for q in KFC), ("class_count", classes, 105, dict(q=flat))])
    pin_timing_capture(tmp_path, raw, "fit", dict(routed_controls=[capture], held_out=[held_out_capture(model)]))
    table = bytes(1 << 15)
    (tmp_path / "table").write_bytes(table)
    digest = bytes_sha256hex(table)
    storage = RoutedStorage(BF, resolve_activation_contract(BF), "sm_121", "value", 256, 256, ((digest,)*3,)*8)
    raw["resident_inventory"] = [backing(f"{q}/{module}", module, "stack", storage.parts([(q,q)]*8)[0]) for q in KFC]
    for q in KFC:
        for i in range(len(roles)):
            raw["evidence"][f"served_table.0.{module}.{BF}.bf16_unquantized.{i}.{q}"] = dict(
                path="table", byte_count=len(table), sha256=digest)
    receipt, _ = seal(tmp_path, raw)
    formats = {q: receipt.scope.operators[f"{q}/{module}"].formats[0] for q in KFC}
    winner = (*KFC, 512, 512)
    losses = {r: {f: int(q < winner[i//3]) for q, f in formats.items()} for i, r in enumerate(roles)}
    blobs = {(r, f): 1 for r in roles for f in formats.values()}
    size = sum(len(pack_fused([(r.split(".")[-1], 256, b"x")])) for r in roles)
    wire = {(module, f): size for f in formats.values()}
    times = {(D, f"{q}/{module}"): 100 for q in KFC}
    spec = mixed_spec_from_json(dict(kind="routed_mixed", granularity="tiered_dp", tier_rungs=list(KFC), target_rungs=[768]))
    assert spec.max_strata == 4
    menu, = compose_spec_menus(spec, receipt, module, roles, "input", losses, wire, blobs, times)
    if classes == 5:
        assert menu.options == ()
    else:
        option, = menu.options
        assert option.assignment == {role: formats[winner[i//3]] for i, role in enumerate(roles)}
        assert option.resident_bytes == (routed_size(BF, [(768, 768)]*8),) and option.wire_bytes == size


def test_continuous_partition_prices_eight_distinct_profiles():
    from tests.test_pact_tier2 import curve

    curves = {}
    for i, q in enumerate(EIGHT):
        for p in ("gate", "up", "down"):
            name = f"experts.{i}.{p}_proj"
            curves[name] = replace(curve(name, {512: 1., 1408: 0.}, structure="routed_moe"), rates=(q,))
    storage = RoutedStorage(BF, resolve_activation_contract(BF), "sm_121", "value", 512, 512, (("a"*64,)*3,)*8)
    result = partition_experts(curves, storage, max_classes=8, byte_price=1)
    assert [c["q256"]["w2"][0] for c in result.metadata["expert_classes"]] == list(EIGHT)
    assert result.choice.resident_bytes == storage.parts([(q, q) for q in EIGHT])[0]
    for invalid in (0, 9, True):
        with pytest.raises(ValueError, match="max_classes"):
            partition_experts(curves, storage, max_classes=invalid, byte_price=1)


def test_release_keeps_four_classes_by_default_and_can_select_eight():
    from prismaquant.pact_release_schedule import share_releases

    units = [f"experts.{i}.w{p}" for i in range(8) for p in (1, 3, 2)]
    formats = [f"{BF}_R{q}" for q in EIGHT]
    rows = [dict(operators=[dict(module="b")], assignment={u: formats[i//3 % k] for i, u in enumerate(units)},
                 resident_bytes=[1], wire_bytes=24, loss=8-k) for k in (4, 8)]
    catalog = {f: dict.fromkeys(units, dict(blob_sha256=d*64, source_wire_sha256=d*64, blob_bytes=1))
               for f, d in zip(formats, "12345678", strict=True)}
    for policy, loss in (({}, "4"), (dict(max_classes=8), "0")):
        result = share_releases(dict(budgets=[dict(resident_bytes=1)], **policy),
            dict(scope_digest="a"*64, blocks=[rows], fixed_wire=0, fixed_resident=[0]), catalog,
            dict(stacks={"b": {}}, fixed_source_bytes={}), members={"b": units}, frames={})
        assert result["releases"][0]["reference_b2_exact"] == loss


def test_mtp_extra_linears_keep_their_bf16_source_bytes(tmp_path):
    from prismaquant.model_profiles import profile_from_config
    from prismaquant.pact_campaign_plan import campaign_plan_documents

    cfg = dict(architectures=["Qwen4MoeForConditionalGeneration"], model_type="qwen4_moe", vision_config=dict(model_type="clip_vision_model"),
               text_config=dict(model_type="qwen4_moe_text", num_hidden_layers=1, num_experts=2, hidden_size=256,
                                vocab_size=512, moe_intermediate_size=256, tie_word_embeddings=False, mtp_num_hidden_layers=1))
    (tmp_path / "config.json").write_bytes(codec.encoded(cfg))
    extra = profile_from_config(cfg).mtp_extra_linear_names()
    assert set(extra) == {"mtp.fc_embedding", "mtp.fc_hidden"}
    tensors = {f"{n}.weight": torch.zeros(256, 256, dtype=torch.bfloat16) for n in extra}
    for prefix in ("model.language_model.layers.0", "mtp.layers.0"):
        tensors[prefix + ".self_attn.o_proj.weight"] = torch.zeros(256, 256, dtype=torch.bfloat16)
        tensors[prefix + ".mlp.experts.gate_up_proj"] = torch.zeros(2, 512, 256, dtype=torch.bfloat16)
        tensors[prefix + ".mlp.experts.down_proj"] = torch.zeros(2, 256, 256, dtype=torch.bfloat16)
    save_file(tensors, tmp_path / "model.safetensors")
    fmt = BF + "_R1024"
    plan, _ = campaign_plan_documents(dict(model=".", tensor_parallel=1, lane="tessera", packed_source_layout="out_first_chunked",
        candidate_formats=dict(dense=[fmt], routed_moe=[fmt]), mtp_formats=dict(dense=fmt, routed_moe=fmt)), tmp_path)
    draft = plan["mtp_plan"]
    assert set(draft["formats"]) == {"mtp.layers.0.self_attn.o_proj", "mtp.layers.0.mlp.experts"}
    for name in extra:
        assert plan["fixed_source_bytes"][name + ".weight"] == 256 * 256 * 2
        assert name not in draft["source_keys"] and name + ".weight" not in draft["entries"]
