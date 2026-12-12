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
    with pytest.raises(ValueError, match="workspace"):
        check_single_layer_vram_fit(PlanView(plan, manifest=manifest), device_bytes=128 * GIB, uma=True)
    with pytest.raises(ValueError, match="lm_head"):
        missing = PlanView(plan, manifest=manifest, reverse_workspace={0: 200000, 1: 1})
        check_single_layer_vram_fit(missing, device_bytes=128 * GIB, uma=True)


@pytest.mark.parametrize("bad", [-1, 1, False, float("inf"), float("nan")])
def test_invalid_reserve(bad: float) -> None:
    with pytest.raises(ValueError, match="reserve_fraction"):
        check_single_layer_vram_fit(PlanView(campaign()[0]), device_bytes=1000, uma=False, reserve_fraction=bad)
