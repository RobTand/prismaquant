"""CPU metadata only. One worker, 2 GiB, no checkpoint payloads."""

from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys
from typing import Any

import pytest

from prismaquant import pact_campaign_io
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.plan_view import (
    DispatchedOp, NumericClass, PlanView, check_numeric_class_compat, check_single_layer_vram_fit,
)

Doc = dict[str, Any]
write: Callable[[Path, str, bytes], Doc] = pact_campaign_io.write
read_pin: Callable[[Path, Doc], Doc] = pact_campaign_io.read_pin
QKV = "model.layers.0.self_attn.qkv_proj"
Q, K, V = (QKV.replace("qkv", role) for role in "qkv")
MOE = "model.layers.1.mlp.experts"
HEAD = "lm_head"
EMB = "model.language_model.embed_tokens"
MTP = "mtp.layers.0.self_attn.o_proj"
NORM = "model.language_model.layers.0.input_layernorm.weight"
FMT = "TESSERA_BF16_K1_R1024"
GIB = 1 << 30


def routed(count: int, hidden: int, width: int) -> Doc:
    units = {}
    for expert in range(count):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            name = f"{MOE}.{expert}.{projection}"
            down = projection == "down_proj"
            units[name] = dict(expert=expert, projection=projection, group="w2" if down else "w13",
                               rows=hidden if down else width, cols=width if down else hidden,
                               tensor=name.replace("model.", "model.language_model.") + ".weight")
    return units


def campaign(tp: int = 1) -> tuple[Doc, Doc]:
    """A reduced Qwen4 plan with the checkpoint, recipe and runtime namespaces."""
    dense = {n: n.replace("model.", "model.language_model.") + ".weight" for n in (Q, K, V, HEAD)}
    experts = routed(2, 128, 64)
    native = QKV.replace("model.", "model.language_model.")
    stack = MOE.replace("model.", "model.language_model.")
    runtime = {n: "language_model." + n for n in (QKV, MOE, HEAD)}
    entry = dict(grid="BF16", q256=1024)
    ranks = [1024] if tp == 1 else [600, 500]
    plan = dict(profile="qwen4_exp", tensor_parallel=tp, output_head_tensor=dense[HEAD],
                producer_modules={QKV: native, HEAD: HEAD}, runtime_modules=runtime, source_keys=dense,
                fixed_members={HEAD: [HEAD]}, fixed_entries={dense[HEAD]: entry}, fixed_source_bytes={NORM: 64},
                expert_units=experts, stacks={MOE: dict(source=stack, layer=1, experts=2)},
                embedding=dict(owner=EMB, tensor=EMB + ".weight", runtime_module="language_model.model.embed_tokens",
                               format=FMT, shape=[256, 128], entry=entry, resident_bytes_by_rank=ranks),
                mtp_plan=dict(formats={MTP: FMT}, members={MTP: [MTP]}, runtime_modules={MTP: MTP},
                              source_keys={MTP: MTP + ".weight"}, expert_units={}, stacks={}),
                rank_shapes={} if tp == 1 else {
                    Q: [64, 128], K: [32, 128], V: [32, 128], HEAD: [128, 128], MTP: [128, 128],
                    **{name: [u["rows"], u["cols"]] for name, u in experts.items()}})

    def frame(size: int, *roles: Doc) -> Doc:
        return dict(family="TESSERA_BF16", resident_bytes_resident_mode=size,
                    container_bytes=777, roles=[dict(q256=1024, **role) for role in roles])

    modules = {
        native: frame(2048, *(dict(tensor=dense[n], rows=rows, cols=128) for n, rows in ((Q, 128), (K, 64), (V, 64)))),
        runtime[HEAD]: frame(4096, dict(tensor=dense[HEAD], rows=256, cols=128)),
        stack: frame(8192, *(u | dict(role=u["projection"]) for u in experts.values())) | dict(structure="routed_moe"),
        EMB: frame(1024, dict(tensor=EMB + ".weight", rows=256, cols=128)) | dict(resident_bytes_by_rank=ranks.copy()),
        MTP: frame(512, dict(tensor=MTP + ".weight", rows=128, cols=128)),
    }
    return plan, dict(modules=modules)


def test_pinned_roster_survives_export_and_input_mutation(tmp_path: Path) -> None:
    before = set(sys.modules)
    plan, manifest = campaign()
    ref = write(tmp_path, "plan_inputs.json", codec.encoded(plan))
    pinned = read_pin(tmp_path, ref)
    view = PlanView(pinned, manifest=manifest)
    assert view.plan_inputs_sha256 == ref["sha256"] == codec.sha256(pinned)
    assert read_pin(tmp_path, ref) == plan
    pinned["mtp_plan"]["members"][MTP].clear()
    manifest["modules"].clear()
    units = {u.name: u for u in view.deployed_units()}
    assert units.keys() == {Q, K, V, *plan["expert_units"], HEAD, EMB, MTP}
    assert (units[EMB].kind, units[EMB].format, units[MTP].kind, units[MTP].format) == ("embed_tokens", FMT, "mtp", FMT)
    assert units[HEAD].kind == "lm_head"
    expected = {QKV: (Q, K, V), MOE: tuple(plan["expert_units"]), HEAD: (HEAD,)}
    assert {op.module: op.members for op in view.dispatched_ops()} == expected
    assert DispatchedOp(HEAD, "language_model.lm_head", (HEAD,)) in view.dispatched_ops()
    assert {u.name for u in PlanView(plan).deployed_units()} == units.keys()
    assert view.rank_local_storage()[0].resident_bytes == 15936
    with pytest.raises(FrozenInstanceError):
        setattr(units[Q], "shape", (1, 1))
    with pytest.raises(FrozenInstanceError):
        setattr(view, "tensor_parallel", 2)
    assert not any(name.startswith("tessera.serving.") for name in sys.modules.keys() - before)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("fmt,grid,q,k,family", [
    ("TESSERA_E2M1_K2_R512_S16", "E2M1x2", 512, 16, "TESSERA_NVFP4"),
    ("TESSERA_E4M3_K1_R1024_S128", "E4M3", 1024, 128, "TESSERA_FP8"),
])
def test_explicit_scale_groups_survive_fixed_and_selected_frames(dynamic: bool, fmt: str, grid: str,
                                                                q: int, k: int, family: str) -> None:
    plan, manifest = campaign()
    entry = dict(grid=grid, q256=q, scale_group_k=k)
    plan["fixed_entries"][plan["source_keys"][HEAD]] = entry
    plan["mtp_plan"].update(formats={MTP: fmt}, entries={MTP + ".weight": entry})
    emb = plan["embedding"]
    if dynamic:
        emb.pop("entry")
        emb.pop("format")
        emb.update(formats=[fmt, "BF16"], reference_format="BF16", entries={fmt: entry},
                   resident_bytes_by_rank={fmt: [1024], "BF16": [65536]})
    else:
        emb.update(format=fmt, entry=entry)
    for name in ("language_model.lm_head", MTP, EMB):
        module = manifest["modules"][name]
        module["family"] = family
        module["roles"][0].update(q256=q, scale_group_k=k)
    assert next(u for u in PlanView(plan).deployed_units() if u.name == EMB).format == ("BF16" if dynamic else fmt)
    units = PlanView(plan, manifest=manifest).deployed_units()
    assert {u.name: u.format for u in units if u.name in (HEAD, EMB, MTP)} == dict.fromkeys((HEAD, EMB, MTP), fmt)


def test_selected_lookup_preserves_the_deployed_inventory() -> None:
    plan, manifest = campaign()
    emb = plan["embedding"]
    emb.update(formats=[FMT, "BF16"], reference_format=emb.pop("format"), entries={FMT: emb.pop("entry")},
               resident_bytes_by_rank={FMT: [1024], "BF16": [65536]})
    assert next(u for u in PlanView(plan).deployed_units() if u.name == EMB).format == FMT
    assert PlanView(plan, manifest=manifest).rank_local_storage()[0].resident_bytes == 15936
    del manifest["modules"][EMB]
    raw = PlanView(plan, manifest=manifest)
    assert next(u for u in raw.deployed_units() if u.name == EMB).format == "BF16"
    assert raw.rank_local_storage()[0].resident_bytes == 15936 - 1024 + 65536
    assert all(op.module != EMB for op in raw.dispatched_ops())


@pytest.mark.parametrize("missing", [EMB, MTP, "language_model.lm_head"])
def test_incomplete_export_refuses(missing: str) -> None:
    plan, manifest = campaign()
    del manifest["modules"][missing]
    with pytest.raises(ValueError, match="manifest modules"):
        PlanView(plan, manifest=manifest)


def test_sidecar_format_and_plan_members_must_agree() -> None:
    plan, manifest = campaign()
    manifest["modules"][MTP]["roles"][0]["q256"] = 768
    with pytest.raises(ValueError, match="fixed format"):
        PlanView(plan, manifest=manifest)
    plan["mtp_plan"]["members"].clear()
    with pytest.raises(ValueError, match="MTP roster"):
        PlanView(plan)
    del plan["mtp_plan"]
    with pytest.raises(ValueError, match="sidecar selections"):
        PlanView(plan | {"mtp_formats": {"dense": FMT}})


def test_custom_topology_and_header_before_export() -> None:
    body, table = "decoder.0.projection", "decoder.0.ngram.weight"
    topology: Doc = dict(blocks=[dict(module=body, members=[body], layer_index=0)], fixed_wire_manifest={})
    plan = dict(tensor_parallel=1, source_keys={body: body + ".weight"}, producer_modules={body: body},
                runtime_modules={body: "projection"}, topology_sha256=codec.sha256(topology), fixed_members={},
                stacks={}, expert_units={}, passthrough={table: "PASSTHROUGH"}, fixed_source_bytes={table: 2 * GIB},
                shared_files=dict(weight_map={table: "ple.safetensors"}))
    view = PlanView(plan, topology=topology, header={body + ".weight": dict(shape=[256, 512])},
                    resident_by_rank={body: [31000]}, reverse_workspace={0: 100})
    assert [u.kind for u in view.deployed_units()] == ["body", "passthrough"]
    assert view.dispatched_ops() == (DispatchedOp(body, "projection", (body,)),)
    assert view.rank_local_storage()[0].resident_bytes == 31000
    assert check_single_layer_vram_fit(view, device_bytes=GIB, uma=False).required_bytes == 262244
    topology["blocks"].clear()
    with pytest.raises(ValueError, match="topology differs"):
        PlanView(plan, topology=topology)


@pytest.mark.parametrize("tp", [1, 2])
def test_stock_vocabulary_is_deployed_once_without_a_dispatch(tmp_path: Path, tp: int) -> None:
    head, embed = "lm_head.weight", EMB + ".weight"
    body = "model.layers.0.mlp.down_proj"
    plan = dict(tensor_parallel=tp, producer_modules={body: body}, runtime_modules={body: body},
                source_keys={body: body + ".weight"}, rank_shapes={body: [128, 128 // tp]},
                stacks={}, expert_units={}, fixed_members={}, fixed_source_bytes={head: 24576, embed: 24576},
                output_head_tensor=head if tp == 2 else None, passthrough={head: "PASSTHROUGH"} if tp == 2 else {})
    pinned = read_pin(tmp_path, write(tmp_path, "plan_inputs.json", codec.encoded(plan)))
    header = {head: dict(shape=[96, 128]), embed: dict(shape=[96, 128]), body + ".weight": dict(shape=[128, 128])}
    prices = {body: [1024] * tp}
    view = PlanView(pinned, header=header, resident_by_rank=prices)
    assert sorted((u.name, u.kind) for u in view.deployed_units()) == sorted(
        [(body, "body"), (HEAD, "lm_head"), (EMB, "embed_tokens")])
    assert view.dispatched_ops() == (DispatchedOp(body, body, (body,)),)
    for rank in view.rank_local_storage(tp):
        # Each stock tensor has 128 padded rows. There is no second charge for the head entry.
        assert rank.resident_bytes == (66560 if tp == 1 else 33792)
        assert set(rank.replicated if tp == 1 else rank.sharded) == {HEAD, EMB, body}
    with pytest.raises(ValueError, match="stock vocabulary"):
        PlanView(pinned, resident_by_rank=prices).rank_local_storage(tp)


def test_tp2_uses_local_prices_and_pinned_shapes() -> None:
    plan, manifest = campaign(2)
    prices = {QKV: [1200, 1200], HEAD: [2400, 2400]}
    with pytest.raises(ValueError, match="exact rank prices"):
        PlanView(plan, manifest=manifest).rank_local_storage(2)
    ranks = PlanView(plan, manifest=manifest, resident_by_rank=prices).rank_local_storage(2)
    assert [(r.tp_rank, r.ep_rank, r.resident_bytes) for r in ranks] == [(0, 0, 12968), (1, 0, 12868)]
    for rank in ranks:
        assert set(rank.sharded) == {Q, K, V, HEAD, EMB}
        assert set(rank.replicated) == {NORM, MTP, *plan["expert_units"]}
    manifest["modules"][plan["producer_modules"][QKV]]["roles"][0]["rows"] = 127
    with pytest.raises(ValueError, match="divisible"):
        PlanView(plan, manifest=manifest, resident_by_rank=prices).rank_local_storage(2)


def test_ep2_owns_whole_experts_and_repeats_dense_frames() -> None:
    plan, manifest = campaign()
    view = PlanView(plan, manifest=manifest, resident_by_rank={MOE: [4100, 4200]})
    ranks = view.rank_local_storage(ep_size=2)
    assert [(r.ep_rank, r.resident_bytes) for r in ranks] == [(0, 11844), (1, 11944)]
    for rank in ranks:
        assert rank.sharded == tuple(f"{MOE}.{rank.ep_rank}.{p}_proj" for p in ("gate", "up", "down"))
        assert set(rank.replicated) == {Q, K, V, HEAD, EMB, MTP, NORM}
    with pytest.raises(ValueError, match="not divisible"):
        view.rank_local_storage(ep_size=3)


@pytest.mark.parametrize(("profile", "block"), [("lfm2_moe", "feed_forward"), ("minimax_m2", "block_sparse_moe")])
def test_routed_projection_aliases_follow_producer_order(tmp_path: Path, profile: str, block: str) -> None:
    # LFM2 layer 10 exports 32 triples with checkpoint names w1, w3, w2.
    module = f"model.layers.10.{block}.experts"
    suffix = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
    experts = {}
    for row in routed(32, 2048, 1792).values():
        name = f"{module}.{row['expert']}.{suffix[row['projection']]}"
        experts[name] = row | dict(tensor=name + ".weight")
    members = tuple(f"{module}.{i}.{role}" for i in range(32) for role in ("w1", "w3", "w2"))
    topology = dict(blocks=[dict(module=module, members=members, layer_index=10)])
    plan = dict(profile=profile, tensor_parallel=1, producer_modules={}, source_keys={}, fixed_members={},
                stacks={module: dict(source=module, experts=32, layer=10, source_layout="unpacked_per_expert")},
                runtime_modules={module: module}, expert_units=experts, topology_sha256=codec.sha256(topology))
    pinned = read_pin(tmp_path, write(tmp_path, "plan_inputs.json", codec.encoded(plan)))
    for view in (PlanView(pinned, topology=topology), PlanView(pinned)):
        assert view.dispatched_ops() == (DispatchedOp(module, module, members),)
        assert tuple(u.tensor for u in view.deployed_units()) == tuple(n + ".weight" for n in members)
    for bad in ("unknown", "up_proj"):
        pinned["expert_units"][members[0]]["projection"] = bad
        with pytest.raises(ValueError, match="projection"):
            PlanView(pinned)
    del pinned["expert_units"][members[0]]
    with pytest.raises(ValueError, match="incomplete routed stack"):
        PlanView(pinned)


def test_combined_tp_ep_uses_prices_in_physical_rank_order() -> None:
    plan, manifest = campaign(2)
    prices = {QKV: [1200, 1200], HEAD: [2400, 2400], MOE: [4100, 4200, 4300, 4400]}
    view = PlanView(plan, manifest=manifest, resident_by_rank=prices)
    assert [(r.ep_rank, r.tp_rank, r.resident_bytes) for r in view.rank_local_storage(2, 2)] == [
        (0, 0, 8876), (0, 1, 8876), (1, 0, 9076), (1, 1, 9076)]
    with pytest.raises(ValueError, match="tp_size"):
        view.rank_local_storage()
    plan["embedding"]["resident_bytes_by_rank"] = [600]
    with pytest.raises(ValueError, match="embedding rank bytes"):
        PlanView(plan, manifest=manifest)


def test_pinned_fixed_residency_includes_gather_and_excludes_draft_copy() -> None:
    plan, manifest = campaign()
    topology = dict(blocks=[dict(module=QKV, members=[Q, K, V]), dict(module=MOE, members=list(plan["expert_units"]))],
                    fixed_wire_manifest={HEAD: FMT}, fixed_resident=[1088])
    plan["topology_sha256"] = codec.sha256(topology)
    items = dict(mtp_draft_embed_head_duplicate_bytes=400, embedding_gather_bytes=1024)
    manifest["totals"] = dict(per_rank=dict(tp_size=1, ranks=[dict(rank=0, items=items)]))
    view = PlanView(plan, manifest=manifest, topology=topology)
    assert view.rank_local_storage()[0].resident_bytes == 16336


@pytest.mark.parametrize("draft", [False, True])
def test_stage_zero_tp1_excludes_optional_weights_and_shared_files(draft: bool) -> None:
    plan, manifest = campaign()
    if not draft:
        del plan["mtp_plan"], manifest["modules"][MTP]
    shared = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    plan["shared_files"] = dict(weight_map={shared: "ple.safetensors"}, payload_bytes=40960917504)
    # Aggregate the Qwen4-35B v88 fixed inventory by component.
    plan["fixed_source_bytes"] = {NORM: 756476440, "model.visual.patch_embed.weight": 893142496,
                                  "mtp.norm.weight": 45819392, shared: 40960917504}
    topology = dict(blocks=[dict(module=QKV, members=[Q, K, V]), dict(module=MOE, members=list(plan["expert_units"]))],
                    fixed_wire_manifest={HEAD: FMT}, fixed_resident=[1695439352])
    plan["topology_sha256"] = codec.sha256(topology)
    plain = PlanView(plan, manifest=manifest)
    bound = PlanView(plan, manifest=manifest, topology=topology)
    rank, = bound.rank_local_storage()
    assert rank.resident_bytes == (802311704 if draft else 756491800)
    assert set(rank.replicated) == set(plain.rank_local_storage()[0].replicated)
    assert rank.resident_bytes == plain.rank_local_storage()[0].resident_bytes
    topology["fixed_resident"] = [1695439353]
    plan["topology_sha256"] = codec.sha256(topology)
    with pytest.raises(ValueError, match="fixed_resident"):
        PlanView(plan, manifest=manifest, topology=topology)


@pytest.mark.parametrize("base", [0, 800])
def test_stage_zero_tp2_charges_the_gather_on_top_of_supplied_stock(base: int) -> None:
    plan, manifest = campaign(2)
    plan["fixed_source_bytes"] = {}
    topology = dict(blocks=[dict(module=QKV, members=[Q, K, V]), dict(module=MOE, members=list(plan["expert_units"]))],
                    fixed_wire_manifest={HEAD: FMT}, fixed_resident=[base, base])
    plan["topology_sha256"] = codec.sha256(topology)
    prices = {QKV: [1200, 1200], HEAD: [2400, 2400]}
    view = PlanView(plan, manifest=manifest, topology=topology, resident_by_rank=prices)
    assert [r.resident_bytes for r in view.rank_local_storage(2)] == [12904 + base, 12804 + base]


@pytest.mark.parametrize("bad", [0, -1, True, 1.0, None])
def test_invalid_degrees(bad: Any) -> None:
    view = PlanView(campaign()[0])
    with pytest.raises(ValueError, match="tp_size"):
        view.rank_local_storage(tp_size=bad)
    with pytest.raises(ValueError, match="ep_size"):
        view.rank_local_storage(ep_size=bad)


@pytest.mark.parametrize("field", ["device_arch", "dtype_contract", "grouped_backend", "image_digest"])
def test_numeric_class(field: str) -> None:
    raw = dict(device_arch="sm121", dtype_contract="bf16", grouped_backend="prismaquant_grouped",
               image_digest="sha256:" + "a" * 64)
    expected = NumericClass.from_dict(raw)
    assert expected.to_dict() == raw
    check_numeric_class_compat(expected, NumericClass(**raw))
    with pytest.raises(ValueError, match=field):
        check_numeric_class_compat(expected, replace(expected, **{field: "other"}))
    for bad in (False, None, "", "  ", 2):
        with pytest.raises(ValueError, match=field):
            NumericClass.from_dict(raw | {field: bad})
    with pytest.raises(ValueError, match="fields differ"):
        NumericClass.from_dict(raw | {"other": "value"})


def test_capture_and_serving_keep_distinct_canonical_images() -> None:
    from prismaquant.plan_view import CampaignNumericScope

    capture = dict(device_arch="sm_121", dtype_contract="bf16", grouped_backend="eager", image_digest="AB" * 32)
    serving = capture | dict(grouped_backend="vllm", image_digest="sha256:" + "C" * 64)
    scope = CampaignNumericScope.from_dict(dict(capture=capture, serving=serving))
    assert scope.capture.to_dict() == capture | dict(image_digest="sha256:" + "ab" * 32)
    assert scope.serving.image_digest == "sha256:" + "c" * 64
    with pytest.raises(ValueError, match="serving"):
        CampaignNumericScope.from_dict(dict(capture=capture))


@pytest.mark.parametrize("digest", ["latest", "a" * 63, "g" * 64, "sha256:" * 2 + "a" * 64, "sha512:" + "a" * 64])
def test_numeric_class_requires_a_complete_sha256(digest: str) -> None:
    with pytest.raises(ValueError, match="image_digest"):
        NumericClass.from_dict(dict(device_arch="cpu", dtype_contract="bf16", grouped_backend="eager", image_digest=digest))


@pytest.mark.parametrize(("hidden", "width", "layer_bytes"), [(2048, 512, 1610612736), (7168, 2048, 22548578304)])
def test_qwen4_35b_and_deepseek_671b_reverse(hidden: int, width: int, layer_bytes: int) -> None:
    plan = dict(tensor_parallel=1, producer_modules={}, source_keys={}, runtime_modules={MOE: MOE},
                stacks={MOE: dict(source=MOE, layer=1, experts=256)}, expert_units=routed(256, hidden, width),
                fixed_members={}, fixed_source_bytes={"lm_head.weight": 2 * GIB})
    view = PlanView(plan, reverse_workspace={1: GIB, 2: GIB})
    report = check_single_layer_vram_fit(view, device_bytes=128 * GIB, uma=True)
    assert (report.worst_layer, report.layer_bytes, report.reserve_bytes) == (1, layer_bytes, 18 * GIB)
    assert report.required_bytes == layer_bytes + 3 * GIB
    if hidden == 7168:
        with pytest.raises(ValueError, match="layer 1 reverse needs"):
            check_single_layer_vram_fit(view, device_bytes=16 * GIB, uma=False)
        fit = check_single_layer_vram_fit(view, device_bytes=16 * GIB, uma=False, per_expert_residency=True)
        assert (fit.layer_bytes, fit.allowance_bytes) == (88080384, 14 * GIB)
        with pytest.raises(ValueError, match="allowance"):
            check_single_layer_vram_fit(view, device_bytes=3 * GIB, uma=False, per_expert_residency=True)


def test_reverse_checks_the_simultaneous_peak_and_exact_boundary() -> None:
    plan, manifest = campaign()
    view = PlanView(plan, manifest=manifest, reverse_workspace={0: 200000, 1: 1, 2: 1000})
    fit = check_single_layer_vram_fit(view, device_bytes=396672, uma=False, reserve_fraction=0)
    assert (fit.worst_layer, fit.layer_bytes, fit.persistent_bytes, fit.required_bytes) == (0, 65600, 131072, 396672)
    with pytest.raises(ValueError, match="layer 0"):
        check_single_layer_vram_fit(view, device_bytes=396671, uma=False, reserve_fraction=0)
    fit = check_single_layer_vram_fit(view, device_bytes=453340, uma=False)
    assert (fit.allowance_bytes, fit.reserve_bytes) == (396672, 56668)
    with pytest.raises(ValueError, match="allowance 396671"):
        check_single_layer_vram_fit(view, device_bytes=453339, uma=False)
    with pytest.raises(ValueError, match="workspace"):
        check_single_layer_vram_fit(PlanView(plan, manifest=manifest), device_bytes=128 * GIB, uma=True)
    with pytest.raises(ValueError, match="lm_head"):
        missing = PlanView(plan, manifest=manifest, reverse_workspace={0: 200000, 1: 1})
        check_single_layer_vram_fit(missing, device_bytes=128 * GIB, uma=True)


@pytest.mark.parametrize("bad", [-1, 1, False, float("inf"), float("nan")])
def test_invalid_reserve(bad: float) -> None:
    with pytest.raises(ValueError, match="reserve_fraction"):
        check_single_layer_vram_fit(PlanView(campaign()[0]), device_bytes=1000, uma=False, reserve_fraction=bad)


def test_host_lookup_has_no_cuda_bytes_and_unpadded_host_rows():
    """P1-5 regression: public PlanView validates supplied plan/manifest CUDA [0, 0] and host [8192, 4096] vectors."""
    from copy import deepcopy

    plan, manifest = campaign(tp=2)
    owner, tensor, host = EMB, EMB + ".weight", "BF16_HOST"
    manifest = deepcopy(manifest)
    manifest["modules"].pop(owner, None)
    prices = {QKV: [1200, 1200], HEAD: [2400, 2400]}
    valid_host = dict(tensor=tensor, placement="host_pinned", dtype="bfloat16", rows=96, cols=64,
                      resident_bytes=0, resident_bytes_by_rank=[0, 0],
                      host_resident_bytes=12288, host_resident_bytes_by_rank=[8192, 4096])
    explicit_emb = dict(owner=owner, tensor=tensor, runtime_module="language_model.model.embed_tokens",
                        formats=["BF16", host], entries={}, reference_format=host, shape=[96, 64],
                        resident_bytes_by_rank={"BF16": [8192, 8192], host: [0, 0]},
                        host_resident_bytes_by_rank={host: [8192, 4096]})
    discrete_plan = dict(plan, unified_memory=False, embedding=explicit_emb)
    view = PlanView(discrete_plan)
    assert {u.name: u for u in view.deployed_units()}[owner].format == host
    # Explicit plan with nonzero CUDA bytes or wrong host bytes must fail closed through public PlanView.
    bad_cuda = dict(discrete_plan, embedding=dict(explicit_emb, resident_bytes_by_rank={"BF16": [8192, 8192], host: [1, 0]}))
    with pytest.raises(ValueError, match="embedding price differs"):
        PlanView(bad_cuda)
    bad_plan_host = dict(discrete_plan, embedding=dict(explicit_emb, host_resident_bytes_by_rank={host: [8192, 8192]}))
    with pytest.raises(ValueError, match="embedding host bytes differ"):
        PlanView(bad_plan_host)
    # Neutral plan + manifest with valid host_pinned_modules passes and contributes 0 CUDA bytes on every TP rank.
    neutral_emb = dict(owner=owner, tensor=tensor, runtime_module="language_model.model.embed_tokens",
                       formats=["BF16"], entries={}, reference_format="BF16", shape=[96, 64],
                       resident_bytes_by_rank={"BF16": [8192, 8192]})
    neutral_plan = dict(plan, embedding=neutral_emb)
    bf16_view = PlanView(neutral_plan, manifest=manifest, resident_by_rank=prices)
    valid_manifest = dict(manifest, host_pinned_modules={owner: valid_host})
    manifest_view = PlanView(neutral_plan, manifest=valid_manifest, resident_by_rank=prices)
    assert {u.name: u for u in manifest_view.deployed_units()}[owner].format == host
    assert [b.resident_bytes - h.resident_bytes for b, h in zip(
        bf16_view.rank_local_storage(2), manifest_view.rank_local_storage(2), strict=True)] == [8192, 8192]
    for bad_record in (dict(valid_host, resident_bytes_by_rank=[1, 0]),
                       dict(valid_host, host_resident_bytes_by_rank=[8192, 8192]),
                       dict(valid_host, host_resident_bytes=12289)):
        with pytest.raises(ValueError, match="embedding host manifest differs"):
            PlanView(neutral_plan, manifest=dict(manifest, host_pinned_modules={owner: bad_record}))


def test_mcw1_lookup_reads_stage0_pricing_then_the_encoded_carries() -> None:
    """Without a manifest PlanView checks the Stage 0 MCW1 estimate; an export states the carries that decide each rank."""
    from copy import deepcopy

    plan, manifest = campaign(tp=2)
    fmt = "TESSERA_MCW1_K7_R1024"
    # [256 x 128] at TP2, k = 7: 128 rows of 56 label bytes, 2 scale bytes and one 4-byte tile header on each rank
    estimate, exact, whole, raw = [8208, 8212], [8012, 7996], 15972, [32768, 32768]
    emb = {k: v for k, v in plan["embedding"].items() if k not in ("format", "entry")} | dict(
        formats=[fmt, "BF16"], reference_format=fmt, resident_bytes_by_rank={fmt: estimate, "BF16": raw},
        entries={fmt: dict(body="MCW1", kind=1, k=7, target_bpw=4.0, tp_axis="column")})
    dyn = dict(plan, embedding=emb, unified_memory=True)
    assert {u.name: u for u in PlanView(dyn).deployed_units()}[EMB].format == fmt
    for bad in (dict(emb, resident_bytes_by_rank={fmt: [8208, 8213], "BF16": raw}),
                dict(emb, entries={fmt: dict(emb["entries"][fmt], grid="BF16")})):
        with pytest.raises(ValueError, match="MCW1"):
            PlanView(dict(dyn, embedding=bad))
    module = dict(family="TESSERA_MCW1", structure="embedding_gather", body="MCW1", tp_axis="column", kind=1, k_hot=7,
                  k_cold=7, split_row=0, target_bpw=4.0, rows=256, cols=128, container_bytes=777,
                  carry_blob_bytes_by_rank=[40, 24], resident_bytes_resident_mode=whole, resident_bytes_by_rank=exact,
                  roles=[dict(tensor=EMB + ".weight", role="embed_tokens", rows=256, cols=128)])
    prices = {QKV: [1200, 1200], HEAD: [2400, 2400]}
    served, raw_lookup = deepcopy(manifest), deepcopy(manifest)
    def fit(tp: int) -> Doc:
        return {"per_rank": {"tp_size": tp, "ranks": [
            dict(rank=r, items=dict(mtp_draft_embed_head_duplicate_bytes=0)) for r in range(tp)]}}
    served["modules"][EMB], served["totals"] = module, fit(2)  # export-arm --fit-tp-size 2
    raw_lookup["modules"].pop(EMB)
    view = PlanView(dyn, manifest=served, resident_by_rank=prices)
    assert {u.name: u for u in view.deployed_units()}[EMB].format == fmt
    assert [b.resident_bytes - m.resident_bytes for b, m in zip(
        PlanView(dyn, manifest=raw_lookup, resident_by_rank=prices).rank_local_storage(2), view.rank_local_storage(2),
        strict=True)] == [r - e for r, e in zip(raw, exact, strict=True)]
    for change, reason in ((dict(carry_blob_bytes_by_rank=[44, 24]), "carry pricing"),
                           (dict(resident_bytes_by_rank=[8013, 7996]), "carry pricing"),
                           (dict(resident_bytes_resident_mode=whole + 1), "carry pricing"),
                           (dict(carry_blob_bytes_by_rank=None), "carry bytes"),
                           (dict(resident_bytes_by_rank=[whole]), "TP fit"),  # a whole table where TP2 was fitted
                           (dict(q256=1024), "MCW1"), (dict(kind=0), "MCW1"), (dict(kind=True), "MCW1"),
                           (dict(roles=[dict(module["roles"][0], tensor="lm_head.weight")]), "MCW1")):
        changed = deepcopy(served)
        changed["modules"][EMB].update(change)
        if change.get("carry_blob_bytes_by_rank", 0) is None:
            del changed["modules"][EMB]["carry_blob_bytes_by_rank"]
        with pytest.raises(ValueError, match=reason):
            PlanView(dyn, manifest=changed, resident_by_rank=prices)
    for totals in ({}, fit(1)):  # an MCW1 export is fitted to the TP ranks
        with pytest.raises(ValueError, match="TP fit"):
            PlanView(dyn, manifest=dict(served, totals=totals), resident_by_rank=prices)
