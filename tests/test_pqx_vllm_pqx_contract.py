"""PrismaQuant releases against the pinned vllm-pqx reader, with the frozen Zstd sidecar (R1 P1-11, P1-12).

This module imports the pinned ``vllm_pqx`` source and ``zstandard``; it runs in the PQX contract lane, which puts
both on the path. A missing dependency is an error here, never a skip."""
import json

import torch
import zstandard  # noqa: F401  The frozen release sidecar is Zstd.
from vllm_pqx.spec import load_and_validate_checkpoint

from prismaquant.exl3_compile import compile_pqx_release
from prismaquant.exl3_spec import read_exl3_sidecar
from tests.pqx_release_fixtures import CONFIG, PRIVATE, Q, K, V, utq, pinned_leaf, rtq1

EXPERTS = "model.layers.0.mlp.experts"


def _publish(tmp_path, leaves, **passthrough):
    out = tmp_path / "release"
    compile_pqx_release(out, leaves, config=CONFIG, private=PRIVATE, sidecar_compression="zstd",
                        passthrough={"model.norm.weight": torch.ones(32, dtype=torch.bfloat16)} | passthrough)
    return out


def _load(out):
    spec = load_and_validate_checkpoint(out)
    assert (out / "quantization_config.json.zst").exists() and read_exl3_sidecar(out)["compat_profile"] == "pqx-1.0"
    return spec


def _native_fp8():
    tensors = {"weight": torch.randn(16, 32).to(torch.float8_e4m3fn), "weight_scale": torch.rand(16, 1) + 0.5}
    return pinned_leaf(dict(quant_format="fp8_e4m3", scale_strategy="channel"), tensors, 512)


def _native_nvfp4():
    tensors = {"weight_packed": torch.randint(0, 255, (16, 16), dtype=torch.uint8),
               "weight_scale": (torch.rand(16, 2) + 0.5).to(torch.float8_e4m3fn),
               "weight_global_scale": torch.ones(1)}
    return pinned_leaf(dict(quant_format="nvfp4", scale_strategy="tensor_group", group_size=16), tensors, 512)


def test_pure_utq1_release_loads_through_vllm_pqx(tmp_path):
    spec = _load(_publish(tmp_path, {Q: utq(4.5), K: utq(2)}))
    assert {leaf.quant_format for leaf in spec.leaves.values()} >= {"utq1"}


def test_hybrid_utq1_rtq1_and_bf16_scale_releases_load(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _load(_publish(tmp_path / "a", {Q: utq(4.5), V: rtq1()}))
    _load(_publish(tmp_path / "b", {Q: utq(4, dtype=torch.bfloat16)}))


def test_native_and_bf16_leaf_releases_load(tmp_path):
    bf16 = pinned_leaf(dict(quant_format="bf16"), {"weight": torch.ones(16, 32, dtype=torch.bfloat16)}, 512)
    _load(_publish(tmp_path, {Q: utq(4), K: _native_fp8(), V: _native_nvfp4(), "model.layers.0.mlp.down_proj": bf16}))


def test_moe_release_loads(tmp_path):
    leaves = {f"{EXPERTS}.{e}.{p}": utq(4, k=32, n=16) if p != "down_proj" else utq(4, k=16, n=32)
              for e in (0, 1) for p in ("gate_proj", "up_proj", "down_proj")}
    _load(_publish(tmp_path, leaves))


def test_zstd_sidecar_round_trips_byte_for_byte(tmp_path):
    out = _publish(tmp_path, {Q: utq(4)})
    raw = zstandard.ZstdDecompressor().decompress((out / "quantization_config.json.zst").read_bytes())
    sidecar = json.loads(raw)
    assert sidecar == read_exl3_sidecar(out) and sidecar["quant_method"] == "pqx"
    assert json.loads((out / "config.json").read_text())["quantization_config"] == {
        k: v for k, v in sidecar.items() if k not in ("leaf_defaults", "leaf_overrides", "tensor_storage")}


# R1 P1-10: residency from the pinned runtime contract, and the live census gate.
import pytest  # noqa: E402
from vllm_pqx import runtime_contract as rc  # noqa: E402

from prismaquant import pqx_runtime  # noqa: E402
from prismaquant.pact_v2_binder import PQX_RUNTIME, utq1_moe_plan_tables, pqx_cohorts, validate_pqx_assignment  # noqa: E402

PQX = dict(compat_profile="extended", runtime=PQX_RUNTIME)


def _dense(k, n, **extra):
    return dict(structure="dense", in_features=k, out_features=n, **extra)


def test_the_pinned_contract_is_verified_before_use(monkeypatch):
    assert pqx_runtime.contract() is rc
    tampered = dict(rc.UTQ1_RUNTIME_CONTRACT, abi_version=2)
    monkeypatch.setattr(rc, "UTQ1_RUNTIME_CONTRACT", tampered)
    with pytest.raises(ValueError, match="differs from the pin"):
        pqx_runtime.contract()


def test_plain_pure_and_fp32_bias_leaves_match_the_contract():
    units = {"bf16": _dense(64, 32), "a": _dense(64, 32, has_bias=True, bias_dtype="FP32")}
    assert validate_pqx_assignment({"bf16": "BF16"}, units, {}, True, 1, **PQX)[1] == (2 * 64 * 32,)
    wire, resident = validate_pqx_assignment({"a": "UTQ1_KA4_M0000"}, units, {}, True, 1, **PQX)
    assert resident == (rc.utq1_leaf_bytes(64, 32, 8, bias_itemsize=4),) == (64 * 32 * 8 // 16 + 2 * 96 + 4 * 32,)
    assert wire == rc.utq1_leaf_bytes(64, 32, 8, bias_itemsize=4, wire=True)


def test_mixed_stacks_add_the_legacy_marker_and_rescale_buffers_only_where_the_runtime_keeps_them():
    q, k, v = "l0.q_proj", "l0.k_proj", "l0.v_proj"
    units = {n: _dense(128, 128) for n in (q, k, v)}
    stack = ((q, k, v),)
    utq_leaf = rc.utq1_leaf_bytes(128, 128, 8)
    rtq1_leaf = 2 * 8 * 8 * 72 + 2 * (128 + 128) + rc.LEGACY_LINEAR_RESIDENT_MARKER_BYTES
    hybrid = {q: "UTQ1_KA4_M0000", k: "EXL3_EXT_KA4_MAAAA", v: "UTQ1_KA4_M0000"}
    policy = dict(PQX, must_understand=["extended_half_rates"])
    _, resident = validate_pqx_assignment(hybrid, units, {}, True, 1, fused=stack, **policy)
    assert resident == (2 * utq_leaf + rtq1_leaf + rc.legacy_stack_rescale_buffer_bytes(128, has_legacy_peak=True),)
    plain = {q: "UTQ1_KA4_M0000", k: "BF16", v: "UTQ1_KA4_M0000"}
    assert validate_pqx_assignment(plain, units, {}, True, 1, fused=stack, **PQX)[1] == (2 * utq_leaf + 2 * 128 * 128,)
    assert pqx_runtime.stacked_admitted(("utq1", "rtq1", "utq1")) and not pqx_runtime.stacked_admitted(("rtq1", "bf16"))


def _experts(layer, count, k, n):
    units, roles = {}, {}
    for e in range(count):
        for p in ("gate", "up", "down"):
            name = f"{layer}.experts.{e}.{p}_proj"
            units[name] = dict(structure="routed_moe", in_features=k if p != "down" else n,
                               out_features=n if p != "down" else k, moe_role=[layer, e, p], rank=0)
    _, roles = pqx_cohorts(units, True, compat_profile="extended")
    return units, roles


def test_moe_tables_use_the_contract_with_zero_bytes_on_an_empty_rank():
    units, roles = _experts("L0", 2, 64, 32)
    tables = utq1_moe_plan_tables(units, roles, True, 2, PQX_RUNTIME)
    assert dict(tables["L0"]) == {("table", 0, "utq1_moe_plan:L0"): (0, (rc.utq1_moe_table_bytes(2, 3, 2) + 256, 0))}
    assert rc.utq1_moe_table_bytes(0, 3, 2) == 0 and pqx_runtime.moe_table_bytes(0, 3, 2) == 0
    expert = "L0.experts.0.down_proj"  # down: K = 32, N = 64
    _, resident = validate_pqx_assignment({expert: "UTQ1_KA4_M0000"}, units, roles, True, 2, **PQX)
    planes = (32 * 64 * 8 // 16, 2 * 32, 2 * 64)
    assert resident == (sum(map(rc.aligned_slab_slot, planes)), 0)
    assert rc.utq1_moe_slab_bytes(planes) == resident[0] + 256  # one slab: slots plus its base slack


def test_a_hybrid_moe_layer_prices_exactly_the_runtime_slab_inventory():
    """R2 #8: UTQ1 K4 gate/up beside strict mul1 K3 down, two gated experts, K = N = 128, one rank. The runtime puts
    every routed plane in the slab and drops both marker kinds, so no routed legacy plane carries a linear marker or
    rescale buffer: 48,696 B, as the pinned runtime's own slab and table formulas count it."""
    units, roles = _experts("L0", 2, 128, 128)
    assignment = {n: "EXL3_K3" if n.endswith("down_proj") else "UTQ1_KA4_M0000" for n in units}
    _, resident = validate_pqx_assignment(assignment, units, roles, True, 1, **PQX)
    (_, (tables,)), = dict(utq1_moe_plan_tables(units, roles, True, 1, PQX_RUNTIME)["L0"]).values()
    planes = [b for n in sorted(units) for b in ((6144, 256, 256) if n.endswith("down_proj") else (8192, 256, 256))]
    runtime = rc.utq1_moe_slab_bytes(planes) + rc.utq1_moe_table_bytes(2, 3, 2)
    assert runtime == 48696 and resident[0] + tables == runtime  # 0 B against the runtime inventory
    linear = {"L0.dense.down_proj": _dense(128, 128)}
    _, alone = validate_pqx_assignment({"L0.dense.down_proj": "EXL3_K3"}, linear, {}, True, 1, **PQX)
    assert alone[0] == 6144 + 256 + 256 + 4  # A linear legacy leaf keeps its live 4 B marker.


def test_a_layer_that_can_exceed_one_shared_slab_is_refused():
    units, roles = _experts("L1", 8, 4096, 2048)
    with pytest.raises(ValueError, match="exceed one shared slab"):
        utq1_moe_plan_tables(units, roles, True, 1, PQX_RUNTIME)


def test_live_census_gate_is_exact_and_requires_native_utq1_routes():
    root = torch.nn.Module()
    root.layer = torch.nn.Module()
    root.layer.register_buffer("trellis", torch.zeros(64, dtype=torch.int16))
    root.layer.register_buffer("su", torch.zeros(16, dtype=torch.float16))
    root.layer.alias = torch.nn.Module()
    root.layer.alias.register_buffer("view", root.layer.su[:8])  # shared storage counts once
    root.layer._pqx_routes = (("utq1", "native"),)
    resident, routes = pqx_runtime.census(root)
    assert resident == 128 + 32 and routes == {"utq1": {"native": 1, "fallback": 0, "plain": 0}}
    pqx_runtime.require_census(resident, routes, 160, utq_selected=True)
    with pytest.raises(ValueError, match="resident delta 1 B"):
        pqx_runtime.require_census(resident + 1, routes, 160, utq_selected=True)
    with pytest.raises(ValueError, match="fallback"):
        pqx_runtime.require_census(resident, {"rtq1": {"native": 0, "fallback": 1, "plain": 0}} | routes, 160,
                                   utq_selected=True)
    with pytest.raises(ValueError, match="no native UTQ1 route"):
        pqx_runtime.require_census(resident, {}, 160, utq_selected=True)


def test_a_sharded_release_keeps_each_leaf_whole_for_stage4_and_the_reader(tmp_path):
    """R2 #9: K = 2048, N = 1024 at 1 MiB shards. The 1,048,576 B trellis fills a shard and its scales and marker stay
    in it, so both Stage 4 fit arms enter that shard, and the pinned reader loads the sharded release."""
    from prismaquant.exl3_qad import fit_selected_and_uniform_arms

    out = tmp_path / "release"
    compile_pqx_release(out, {Q: utq(4, k=2048, n=1024)}, config=CONFIG, private=PRIVATE, sidecar_compression="zstd",
                        passthrough={"model.norm.weight": torch.ones(32, dtype=torch.bfloat16)}, shard_size_mb=1)
    index, = out.glob("*.index.json")
    weight_map = json.loads(index.read_text())["weight_map"]
    assert len(set(weight_map.values())) == 2  # The leaf alone, the norm in the other shard.
    shard, = {weight_map[f"{Q}.{s}"] for s in ("ext.trellis", "su", "sv", "utq1")}
    _load(out)
    r_v = torch.full((1024,), 1.125)
    arms = {name: (out / shard, tmp_path / f"{name}.safetensors", {Q: r_v}, {Q: (2048, 1024)})
            for name in ("selected", "control")}
    receipts = fit_selected_and_uniform_arms(arms)
    assert all(r.updated_tensors == (f"{Q}.sv",) or set(r.updated_tensors) == {f"{Q}.sv"} for r in receipts.values())


def test_malformed_utq1_descriptors_rejected_by_both_producer_and_pinned_reader(tmp_path):
    """R1 P0-1: every malformed UTQ1 descriptor or duplicate token list rejected by vllm-pqx is also refused by producer."""
    import copy
    from prismaquant.exl3_compile import read_checkpoint_headers
    from prismaquant.utq_spec import validate_pqx_1_0

    out = _publish(tmp_path, {Q: utq(2)})
    cfg = json.loads((out / "config.json").read_text())
    sidecar = read_exl3_sidecar(out)
    shards, markers, _, _ = read_checkpoint_headers(out)
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == ["custom_rotation", "utq1"]
    _load(out)

    def _leaf_desc(s):
        ov = s.setdefault("leaf_overrides", {})
        return ov[Q] if Q in ov else s["leaf_defaults"]

    cases = {
        "bool_block_size": lambda c, s: _leaf_desc(s)["rotation"].__setitem__("block_size", False),
        "float_block_size": lambda c, s: _leaf_desc(s)["rotation"].__setitem__("block_size", 0.0),
        "null_logical_shape": lambda c, s: s.setdefault("leaf_overrides", {}).setdefault(Q, {}).__setitem__("logical_shape", None),
        "float_tile_words": lambda c, s: _leaf_desc(s).__setitem__("tile_words", 32.0),
        "duplicate_tokens": lambda c, s: (
            c["quantization_config"].__setitem__("must_understand", ["utq1", "custom_rotation", "utq1"]),
            s.__setitem__("must_understand", ["utq1", "custom_rotation", "utq1"]),
        ),
    }
    cctx = zstandard.ZstdCompressor()
    for name, mutate in cases.items():
        case_dir = tmp_path / f"case_{name}"
        case_dir.mkdir()
        (case_dir / "model.safetensors").symlink_to(out / "model.safetensors")
        bad_cfg, bad_sidecar = copy.deepcopy(cfg), copy.deepcopy(sidecar)
        mutate(bad_cfg, bad_sidecar)
        (case_dir / "config.json").write_text(json.dumps(bad_cfg))
        (case_dir / "quantization_config.json.zst").write_bytes(
            cctx.compress(json.dumps(bad_sidecar, separators=(",", ":")).encode())
        )
        with pytest.raises(ValueError):
            validate_pqx_1_0(bad_cfg, bad_sidecar, shards, markers)
        with pytest.raises(ValueError):
            load_and_validate_checkpoint(case_dir)
