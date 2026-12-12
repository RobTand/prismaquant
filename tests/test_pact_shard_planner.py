"""Stage 1 planning and joins. One CPU, two fit tokens, and less than 1 MiB of fixture data per worker."""
from dataclasses import replace
from itertools import combinations, permutations
from types import SimpleNamespace

import pytest

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.layer_major import LayerMajor
from prismaquant.pact_campaign_io import campaign_json, read_pin, write
from prismaquant.pact_campaign_jobs import join_stage1, plan_stage1_bundles
from prismaquant.pact_shard_planner import HostEnvelope, LayerCostProfile, plan_shards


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
    receipts[0]["inputs"]["numeric_class"] = receipts[1]["numeric_class"] = NUMERIC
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
    receipts[0]["inputs"]["numeric_class"] = receipts[1]["numeric_class"] = NUMERIC | dict(device_arch="gfx1201")
    with pytest.raises(ValueError, match="prior Stage 1 numeric_class"):
        join("cross", **refine)


@pytest.mark.parametrize("other", [dict(device_arch="gfx1201"), dict(grouped_backend="eager"),
                                   dict(dtype_contract="fp16"), dict(image_digest="sha256:" + "b" * 64)])
def test_numeric_class_must_agree_with_shards_and_campaign(draw, other):
    receipts, join = draw
    receipts[0]["numeric_class"] = NUMERIC
    receipts[1]["inputs"]["numeric_class"] = NUMERIC | other
    with pytest.raises(ValueError, match="numeric_class"):
        join("mixed")
    receipts[1]["inputs"]["numeric_class"] = NUMERIC
    with pytest.raises(ValueError, match="numeric_class"):
        join("pin", numeric_class=NUMERIC | other)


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
