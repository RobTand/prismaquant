"""Stage 1 planning and joins. One CPU, one thread and 4 GiB per worker. No model downloads."""
from dataclasses import asdict, replace
from itertools import combinations, permutations
from types import SimpleNamespace

import pytest

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.layer_major import LayerMajor
from prismaquant.pact_campaign_io import campaign_json, read_pin, write
from prismaquant.pact_campaign_jobs import jobs, join_stage1, plan_stage1_bundles
from prismaquant.pact_shard_planner import HostEnvelope, LayerCostProfile, plan_shards
from tests.test_pact_campaign import campaign_checkout, put, stage1_bundle


GIB = 1 << 30
SPARKS = [HostEnvelope(name, 128_000_000_000, startup_s=5) for name in ("sparky", "sparklina")]
LAYER = LayerCostProfile(forward_s=1, reverse_s=2, score_s=3)


def test_qwen4_35b_full_sweeps_and_live_bytes():
    plan = plan_shards([LAYER] * 40, SPARKS, boundary_slot_bytes=2 * GIB, beside_bytes=32 * GIB,
                       head_peak_bytes=2 * GIB, write_behind_bytes=GIB, allocator_margin_bytes=GIB)
    front, back = plan.shards
    # Both workers pay 5 + 40. The front pays 80 + 45. The back pays 50 + 75.
    assert [(s.host, s.first, s.last, s.cost_s) for s in plan.shards] == [
        ("sparky", 0, 14, 170), ("sparklina", 15, 39, 170)]
    assert plan.makespan_s == 170
    assert (front.boundary_slots, back.boundary_slots) == (40, 28)
    assert (front.boundary_bytes, back.boundary_bytes) == (80 * GIB, 56 * GIB)
    assert (front.peak_bytes, back.peak_bytes) == (116 * GIB + (160 << 20), 92 * GIB + (160 << 20))


def test_boundary_counts_match_the_worker_including_the_head():
    # Each zero-based first layer gets one shard. LayerMajor maps inputs 1..40, including the head.
    hosts = [replace(SPARKS[0], name=str(i)) for i in range(40)]
    plan = plan_shards([LAYER] * 40, hosts, boundary_slot_bytes=1)
    assert plan.shards[20].boundary_slots == 23
    for first, shard in enumerate(plan.shards):
        worker = SimpleNamespace(first=first)
        assert shard.first == shard.last == first
        assert shard.boundary_slots == len({LayerMajor._slot(worker, i) for i in range(1, 41)})


def test_explicit_head_and_sparse_roster_checks():
    from prismaquant.pact_shard_planner import layer_major_slot_count

    for first in (0, 20, 21, 39, 40):
        actual = {LayerMajor._slot(SimpleNamespace(first=first), j) for j in range(1, 41)}
        assert layer_major_slot_count(40, first) == len(actual)
    for bad in (True, -1, 41, 1.5):
        with pytest.raises(ValueError):
            layer_major_slot_count(40, bad)
    for bad_roster in ([1, 1], [False], [-1], [3]):
        with pytest.raises(ValueError, match="roster"):
            plan_shards([LAYER] * 3, SPARKS, score_layers=bad_roster, boundary_slot_bytes=1)


@pytest.mark.parametrize("limit", [110_058_520_576, 110 * GIB])
def test_qwen4_v86_separates_the_head_under_the_capture_limit(limit):
    # Model the recorded refusal with 1 GiB slots and synthetic layer times and workspace.
    layers = [LAYER] * 40
    layers[21] = replace(LAYER, score_workspace_bytes=20 * GIB)
    hosts = [HostEnvelope(h.name, limit) for h in SPARKS]
    head = LayerCostProfile(0, 2, 3, 126_739_490_368 - 82 * GIB)
    # v86 topology has 122 blocks at 0..20, 109 at 21..39 and an indexed head.
    widths = [6, 7, 6, 5] + [6, 6, 6, 5] * 9
    parts = [(dict(module=f"model.layers.{i}.proj{n}", layer_index=i), (i, n))
             for i, width in enumerate(widths) for n in range(width)]
    parts.append((dict(module="lm_head", layer_index=40), (40, 0)))
    schedule, bundles = plan_stage1_bundles(parts, dict(source_keys={"lm_head": "lm_head.weight"}), layers, hosts,
                                            head=head, beside_bytes=60 * GIB, prelude_bytes=0, boundary_slot_bytes=GIB)
    assert [(name, len(rows)) for name, rows in bundles] == [
        ("b2-chunk-0-l0-20", 122), ("b2-chunk-1-l21-39", 109), ("b2-chunk-2-l40-40", 1)]
    assert [row for _, rows in bundles for row in rows] == [row for _, row in parts]
    front, back, tail = schedule.shards
    assert front.host != back.host == tail.host
    assert [(s.first, s.last, s.boundary_slots, s.cost_s) for s in schedule.shards] == [
        (0, 20, 40, 185), (21, 39, 22, 137), (40, 40, 3, 45)]
    assert max(s.peak_bytes for s in schedule.shards) <= limit < tail.peak_bytes + 19 * GIB == 126_739_490_368


def test_sparse_scores_pay_for_unscored_traversal_but_skip_their_workspaces():
    layers = [replace(LAYER, score_s=100, score_workspace_bytes=10**15)] * 8
    layers[2] = layers[6] = LAYER
    parts = [(dict(module="later", layer_index=6), "b"), (dict(module="early", layer_index=2), "a")]
    schedule, bundles = plan_stage1_bundles(parts, {}, layers, SPARKS[:1], boundary_slot_bytes=1)
    assert bundles == (("b2-chunk-0-l2-6", ["a", "b"]),)
    assert schedule.makespan_s == 31  # Startup 5, full forward 8, reverse 12 and two scores.
    assert schedule == plan_shards(layers, SPARKS[:1], score_layers=[2, 6], boundary_slot_bytes=1)


def test_head_only_fixed_only_and_wire_only_repairs():
    plan = dict(source_keys={"lm_head": "lm_head.weight"}, fixed_members={"fixed": ["fixed"]})
    args = plan, [LAYER] * 8, SPARKS
    schedule, bundles = plan_stage1_bundles([(dict(module="lm_head"), "head")], *args, boundary_slot_bytes=1)
    assert bundles == (("b2-chunk-0-l8-8", ["head"]),)
    assert schedule.shards[0].boundary_slots == 3
    schedule, bundles = plan_stage1_bundles([(dict(module="fixed", layer_index=3), "fixed")], *args,
                                            boundary_slot_bytes=10**15)
    assert bundles == (("b2-chunk-0-l3-3", ["fixed"]),)
    assert schedule.shards[0].boundary_slots == 0
    empty, bundles = plan_stage1_bundles([], *args, boundary_slot_bytes=1)
    assert empty.shards == bundles == () and empty.makespan_s == 0


def test_short_decoder_can_fit_a_joint_sweep_when_the_head_alone_cannot():
    # Two decoder inputs fit. The separate head reservation of three does not.
    memory = dict(boundary_slot_bytes=1, prelude_bytes=0, head=LayerCostProfile(0, 2, 3))
    hosts = [HostEnvelope("small", 2)]
    with pytest.raises(ValueError, match="layer 2"):
        plan_shards([LAYER] * 2, hosts, score_layers=[2], **memory)
    joint, = plan_shards([LAYER] * 2, hosts, **memory).shards
    assert (joint.first, joint.last, joint.peak_bytes) == (0, 2, 2)


def test_pinned_planning_assigns_the_host_to_each_job(campaign_checkout, put, tmp_path):
    work, out = tmp_path / "work", tmp_path / "jobs"
    (tmp_path / "model").mkdir()
    blocks = [dict(module=f"layers.{i}.dense", members=[f"proj{i}"], layer_index=i) for i in (0, 4)]
    topology = put("topo", dict(blocks=blocks))
    plan = put("plan", dict(topology_sha256=topology["sha256"], model=str(tmp_path / "model"), shared_files={},
                            fixed_members={}, stacks={}))
    for block in blocks:
        root = work / f"wire-{block['module']}-0-1"
        ref = write(root, "wire-shard.json", codec.encoded(dict(inputs=dict(block=block["module"], start=0, end=1))))
        write(root, "wire-shard.pin.json", codec.encoded(ref))
    profile = dict(plan_inputs_sha256=plan["sha256"], layers=[asdict(LAYER)] * 5, boundary_slot_bytes=1,
                   hosts=list(map(asdict, reversed(SPARKS))))
    scope = dict(capture=NUMERIC, serving=NUMERIC | dict(image_digest="b" * 64))
    spec = dict(stage="stage1", image="capture@" + NUMERIC["image_digest"], plan_inputs=plan, topology=topology,
                numeric_scope=scope,
                measurement={}, work_dir=str(work), experts_per_shard=1, stage1_planning=put("profile", profile))
    jobs(spec, tmp_path, out, out)
    rows = campaign_json((out / "jobs.json").read_bytes())
    assert [(row["name"], row["placement"], row["allowed_hosts"]) for row in rows] == [
        ("b2-chunk-0-l0-0", "host:sparklina", ["sparklina"]), ("b2-chunk-1-l4-4", "host:sparky", ["sparky"])]
    assert [read_pin(out, row["spec"])["shards"][0]["block"] for row in rows] == [b["module"] for b in blocks]
    assert all(read_pin(out, row["spec"])["expected_numeric_class"] == NUMERIC for row in rows)
    with pytest.raises(ValueError, match="plan"):
        jobs(spec | dict(stage1_planning=put("wrong", dict(profile, plan_inputs_sha256="0" * 64))), tmp_path, out, out)
    with pytest.raises(ValueError, match="host"):
        jobs(spec | dict(stage1_planning=put("foreign", dict(profile, hosts=[dict(name="other", device_bytes=1)]))),
             tmp_path, out, out)


def test_memory_forces_three_sweeps_and_counts_serial_work():
    layers = [LayerCostProfile(1, 1, 1, w) for w in (0, 0, 0, 0, 10, 10, 30, 30)]
    hosts = [HostEnvelope(name, 80, startup_s=1) for name in ("a", "b")]
    plan = plan_shards(layers, hosts, prelude_bytes=0, boundary_slot_bytes=10)
    assert [(s.first, s.last, s.cost_s, s.peak_bytes) for s in plan.shards] == [
        (0, 3, 21, 80), (4, 5, 15, 80), (6, 7, 13, 80)]
    a, b, c = plan.shards
    assert a.host != b.host == c.host
    assert plan.makespan_s == 28
    layers[6] = replace(layers[6], score_workspace_bytes=31)
    with pytest.raises(ValueError, match="layer 6"):
        plan_shards(layers, hosts, prelude_bytes=0, boundary_slot_bytes=10)


def test_discrete_device_and_whole_plane_have_separate_limits():
    def schedule(host):
        return plan_shards([LAYER] * 5, [host], boundary_slot_bytes=10, prelude_bytes=0, beside_bytes=20)

    discrete = HostEnvelope("card", 20, host_bytes=50, uma=False)
    assert schedule(discrete).shards[0].peak_bytes == 70
    assert schedule(replace(discrete, device_bytes=70, host_bytes=0)).shards[0].peak_bytes == 70
    assert plan_shards([LAYER] * 5, [HostEnvelope("tiny", 1), discrete], boundary_slot_bytes=10,
                       prelude_bytes=0, beside_bytes=20) == schedule(discrete)
    for host in (replace(discrete, uma=True), replace(discrete, device_bytes=19, host_bytes=1000),
                 replace(discrete, device_bytes=45, host_bytes=25)):
        with pytest.raises(ValueError, match="no host"):
            schedule(host)


def test_heterogeneous_plan_matches_all_small_partitions_and_host_orders():
    hosts = [HostEnvelope("slow", 6), HostEnvelope("fast", 8, speed=2), HostEnvelope("other", 8, startup_s=4)]
    layers = [LayerCostProfile(1, i, score) for i, score in enumerate((4, 8, 6, 1, 14, 12, 30, 4))]
    plan = plan_shards(layers, hosts, boundary_slot_bytes=1, prelude_bytes=0)
    assert plan == plan_shards(layers, hosts, boundary_slot_bytes=1, prelude_bytes=0)
    assert {s.host for s in plan.shards} == {"slow", "fast", "other"}
    candidates = []
    for a, b in combinations(range(1, 8), 2):
        for order in permutations(hosts):
            spans = [(0, a), (a, b), (b, 8)]
            if any(i < 5 and h.name == "slow" for (i, _), h in zip(spans, order)):
                continue
            candidates.append(max(h.startup_s + (8 + sum(range(i, 8)) + sum(l.score_s for l in layers[i:j])) / h.speed
                                  for (i, j), h in zip(spans, order)))
    assert plan.makespan_s == min(candidates)


def test_bundle_hook_keeps_layer_order_and_head():
    parts = [({"module": "model.layers.1.down"}, "down"), ({"module": "lm_head"}, "head"),
             ({"module": "up", "layer_index": 0}, "up"), ({"module": "fixed", "layer_index": 0}, "fixed")]
    plan = {"source_keys": {"lm_head": "lm_head.weight"}}
    schedule, bundles = plan_stage1_bundles(parts, plan, [LAYER] * 2, SPARKS, boundary_slot_bytes=1)
    assert [s.host for s in schedule.shards] == ["sparky", "sparklina"]
    assert bundles == (("b2-chunk-0-l0-0", ["up", "fixed"]), ("b2-chunk-1-l1-1", ["down", "head"]))
    with pytest.raises(ValueError, match="roster"):
        plan_stage1_bundles(parts, plan, [LAYER], SPARKS, boundary_slot_bytes=1)


@pytest.mark.parametrize("layers, hosts, slot", [
    ([], SPARKS, 1), ([LAYER], [], 1), ([LAYER], SPARKS * 2, 1),
    ([replace(LAYER, reverse_s=float("nan"))], SPARKS, 1), ([LAYER], SPARKS, -1),
    ([replace(LAYER, score_workspace_bytes=-1)], SPARKS, 1), ([LAYER], [HostEnvelope("h", 10, speed=0)], 1),
])
def test_invalid_plan_inputs(layers, hosts, slot):
    with pytest.raises(ValueError):
        plan_shards(layers, hosts, boundary_slot_bytes=slot)


NUMERIC = dict(device_arch="sm_121", dtype_contract="bf16", grouped_backend="grouped_experts",
               image_digest="sha256:" + "a" * 64)


def test_worker_observes_the_runtime_on_every_shard(tmp_path, stage1_bundle, monkeypatch):
    run = stage1_bundle
    digest = run.spec["image"].split("@")[1]
    monkeypatch.setenv("PACT_IMAGE_DIGEST", digest)
    out = tmp_path / "observed"
    out.mkdir()
    run.stage(run.spec | dict(shards=run.parts), tmp_path, out, device="cpu")
    refs = read_pin(out, campaign_json((out / "bundle.pin.json").read_bytes()))["shards"]
    observed = dict(device_arch="cpu", grouped_backend="eager", dtype_contract="bf16", image_digest=digest)
    assert [read_pin(out, ref)["numeric_class"] for ref in refs] == [observed] * len(run.parts)
    pins = [dict(ref, path=str(out / ref["path"])) for ref in refs]
    joined = tmp_path / "joined"
    join_stage1(run.spec | dict(shards=pins, expected_numeric_class=observed), tmp_path, joined)
    assert campaign_json((joined / "catalog.json").read_bytes())["stage1_inputs"]["numeric_class"] == observed
    (tmp_path / "wrong").mkdir()
    with pytest.raises(ValueError, match="device_arch"):
        run.stage(run.spec | run.parts[0] | dict(expected_numeric_class=observed | dict(device_arch="sm_121")),
                  tmp_path, tmp_path / "wrong", device="cpu")


@pytest.fixture
def draw(tmp_path):
    import torch
    from safetensors.torch import save

    def put(name, data):
        return write(tmp_path, name, codec.encoded(data))

    block = dict(module="dense", members=["up", "down"], candidate_formats=[["bf", "BF16"]])
    topology = put("topology", dict(blocks=[block]))
    plan = put("plan", dict(fixed_members={}, topology_sha256=topology["sha256"]))
    ids = write(tmp_path, "fit", save(dict(input_ids=torch.tensor([[3, 7]]))))
    source = put("source", {"weights": "c" * 64})
    spec = dict(topology=topology, plan_inputs=plan, source_files=source, fit_ids=ids, k_probes=1, seed_base=42)
    receipts = []
    for i, unit in enumerate(block["members"]):
        blob = write(tmp_path, unit, unit.encode())
        record = dict(file=unit, blob_bytes=len(unit), blob_sha256=blob["sha256"],
                      source_wire_sha256=blob["sha256"], identity=dict(unit=unit))
        cache = put(unit + "-cache", dict(catalog={"BF16": {unit: record}}))
        cost = put(unit + "-cost", dict(total_seqs=1, seq_len=2, k_probes=1, seed_base=42, token_scope="all",
                   probe_distribution="rademacher", temperature=1., components=["W", "A", "WA"],
                   weights_sha256="c" * 64, routing_traces_sha256=None, plan_inputs_sha256=plan["sha256"],
                   fit_ids_sha256=ids["sha256"], per_unit={unit: {"BF16": dict(b2=i + 1, wire_sha256=blob["sha256"])}}))
        bounds = dict(block="dense", start=i, end=i + 1)
        receipts.append(dict(**bounds, inputs=spec | bounds, cache=cache, sensitivity=cost))

    def join(label, **pins):
        refs = [put(f"{label}-{i}", receipt) for i, receipt in enumerate(receipts)]
        out = tmp_path / label
        join_stage1(spec | dict(shards=refs) | pins, tmp_path, out)
        return campaign_json((out / "catalog.json").read_bytes())

    return receipts, join


def test_legacy_and_typed_draws_and_refinement(draw, tmp_path):
    receipts, join = draw
    legacy = join("legacy")
    assert "numeric_class" not in legacy["stage1_inputs"]
    inputs = receipts[0]["inputs"]
    assert legacy["stage1_draw_sha256"] == codec.sha256([
        inputs["plan_inputs"]["sha256"], None, inputs["fit_ids"]["sha256"], *[None] * 8,
        inputs["source_files"]["sha256"], 1, 42, None, None])
    receipts[0]["numeric_class"] = receipts[1]["numeric_class"] = NUMERIC
    receipts[0]["inputs"]["numeric_class"] = NUMERIC
    typed = join("typed", numeric_class=NUMERIC)
    assert typed == join("agreed")
    assert typed["stage1_inputs"]["numeric_class"] == NUMERIC
    assert typed["stage1_draw_sha256"] != legacy["stage1_draw_sha256"]
    refs = campaign_json((tmp_path / "typed/sensitivity.json").read_bytes())
    assert [read_pin(tmp_path, ref)["per_unit"][name]["BF16"]["b2"]
            for ref, name in zip(refs, ("up", "down"), strict=True)] == [1, 2]
    prior = {name: write(tmp_path, name, (tmp_path / f"typed/{name}.json").read_bytes())
             for name in ("catalog", "sensitivity")}
    refine = dict(previous=prior, unit_formats={"up": ["BF16"], "down": ["BF16"]})
    assert join("same", **refine)["stage1_draw_sha256"] == typed["stage1_draw_sha256"]
    typed["stage1_inputs"]["numeric_class"] = NUMERIC | dict(device_arch="gfx1201")
    altered = write(tmp_path, "altered", codec.encoded(typed))
    with pytest.raises(ValueError, match="numeric_class"):
        join("swapped", **(refine | dict(previous=prior | dict(catalog=altered))))
    receipts[0]["inputs"]["numeric_class"] = receipts[0]["numeric_class"] = receipts[1]["numeric_class"] = (
        NUMERIC | dict(device_arch="gfx1201"))
    with pytest.raises(ValueError, match="prior Stage 1 numeric_class"):
        join("cross", **refine)


@pytest.mark.parametrize("other", [dict(device_arch="gfx1201"), dict(grouped_backend="eager"),
                                   dict(dtype_contract="fp16"), dict(image_digest="sha256:" + "b" * 64)])
def test_numeric_class_must_agree_with_shards_and_campaign(draw, other):
    receipts, join = draw
    receipts[0]["numeric_class"] = NUMERIC
    receipts[1]["numeric_class"] = NUMERIC | other
    with pytest.raises(ValueError, match="numeric_class"):
        join("mixed")
    receipts[1]["numeric_class"] = NUMERIC
    with pytest.raises(ValueError, match="numeric_class"):
        join("pin", numeric_class=NUMERIC | other)
    with pytest.raises(ValueError, match="numeric_class"):
        join("expected", expected_numeric_class=NUMERIC | other, allow_historical_replay=True)


def test_historical_draw_needs_explicit_permission_when_a_class_is_expected(draw):
    _, join = draw
    expected = dict(expected_numeric_class=NUMERIC)
    legacy = join("legacy")
    for value in (False, 1, "true"):
        with pytest.raises(ValueError, match="numeric_class"):
            join(f"absent-{value}", **expected, allow_historical_replay=value)
    assert join("history", **expected, allow_historical_replay=True) == legacy


def test_only_pinned_worker_observations_can_bind_the_draw(draw):
    receipts, join = draw
    expected = dict(expected_numeric_class=NUMERIC)
    for row in receipts:
        row["inputs"]["numeric_class"] = NUMERIC
    with pytest.raises(ValueError, match="numeric_class"):
        join("copied", **expected)
    receipts[0]["numeric_class"] = NUMERIC
    with pytest.raises(ValueError, match="numeric_class"):
        join("mixed", **expected, allow_historical_replay=True)
    receipts[1]["numeric_class"] = NUMERIC | dict(image_digest="A" * 64)
    scope = dict(capture=NUMERIC, serving=NUMERIC | dict(image_digest="b" * 64))
    joined = join("canonical", numeric_scope=scope)
    assert joined["stage1_inputs"]["numeric_class"] == NUMERIC
    assert joined == join("expected", **expected)
    with pytest.raises(ValueError, match="numeric_class"):
        join("wrong-lane", numeric_scope=scope | dict(capture=scope["serving"]))


def test_missing_malformed_and_conflicting_declarations_fail_closed(draw):
    receipts, join = draw
    with pytest.raises(ValueError, match="numeric_class"):
        join("required", numeric_class=NUMERIC)
    for i in range(2):
        receipts[i]["numeric_class"] = NUMERIC
        with pytest.raises(ValueError, match="numeric_class"):
            join(f"missing-{i}")
        del receipts[i]["numeric_class"]
    for i, bad in enumerate((None, {}, NUMERIC | dict(extra="ambiguous"), NUMERIC | dict(device_arch=" "))):
        receipts[0]["numeric_class"] = receipts[1]["numeric_class"] = bad
        with pytest.raises(ValueError, match="numeric_class"):
            join(f"bad-{i}")
    receipts[0]["numeric_class"] = receipts[1]["numeric_class"] = NUMERIC
    for receipt in receipts:
        receipt["inputs"]["image"] = "capture@sha256:" + "d" * 64
    with pytest.raises(ValueError, match="numeric_class differs from the draw image"):
        join("image")
    receipts[0]["inputs"]["numeric_class"] = NUMERIC | dict(grouped_backend="eager")
    with pytest.raises(ValueError, match="conflicting Stage 1 numeric_class"):
        join("conflict")
