"""PrismaQuant releases against the pinned vllm-pqx reader, with the frozen Zstd sidecar (R1 P1-11, P1-12).

This module imports the pinned ``vllm_pqx`` source and ``zstandard``; it runs in the PQX contract lane, which puts
both on the path. A missing dependency is an error here, never a skip."""
import json
from pathlib import Path

import torch
import zstandard  # noqa: F401  The frozen release sidecar is Zstd.
from vllm_pqx.spec import load_and_validate_checkpoint

from prismaquant import urtq_spec
from prismaquant.pqx_compile import compile_pqx_release
from prismaquant.pqx_spec import read_pqx_sidecar
from tests.pqx_release_fixtures import CONFIG, PRIVATE, Q, K, V, urtq, pinned_leaf, rtq1

EXPERTS = "model.layers.0.mlp.experts"


def _publish(tmp_path, leaves, **passthrough):
    out = tmp_path / "release"
    compile_pqx_release(out, leaves, config=CONFIG, private=PRIVATE, sidecar_compression="zstd",
                        passthrough={"model.norm.weight": torch.ones(32, dtype=torch.bfloat16)} | passthrough)
    return out


def _load(out):
    spec = load_and_validate_checkpoint(out)
    assert (out / "quantization_config.json.zst").exists() and read_pqx_sidecar(out)["compat_profile"] == "pqx-1.0"
    return spec


def _native_fp8():
    tensors = {"weight": torch.randn(16, 32).to(torch.float8_e4m3fn), "weight_scale": torch.rand(16, 1) + 0.5}
    return pinned_leaf(dict(quant_format="fp8_e4m3", scale_strategy="channel"), tensors, 512)


def _native_fp8_block():
    tensors = {"weight": torch.randn(16, 32).to(torch.float8_e4m3fn), "weight_scale_inv": torch.rand(1, 1) + 0.5}
    return pinned_leaf(dict(quant_format="fp8_e4m3", scale_strategy="block", block_structure=[128, 128]), tensors, 512)


def test_pure_urtq1_release_loads_through_vllm_pqx(tmp_path):
    spec = _load(_publish(tmp_path, {Q: urtq(4.5), K: urtq(2)}))
    assert {leaf.quant_format for leaf in spec.leaves.values()} >= {"urtq1"}


def test_the_producer_and_the_reader_admit_the_same_rates_and_bytes(tmp_path):
    """A 1 and 1.5 bit release loads, and each of the 14 rates prices the resident and wire bytes of the runtime."""
    _load(_publish(tmp_path, {Q: urtq(1), K: urtq(1.5), V: urtq(2)}))
    assert tuple(map(urtq_spec.k2_of, urtq_spec.RATES)) == rc.URTQ1_RUNTIME_CONTRACT["k2"]
    for rate in urtq_spec.RATES:
        k2, layout = urtq_spec.k2_of(rate), urtq_spec.urtq_linear_bytes(5120, 2304, rate)
        assert (layout.resident_bytes, layout.disk_bytes) == tuple(rc.urtq1_leaf_bytes(5120, 2304, k2, wire=w) for w in (False, True))
        assert validate_pqx_assignment({"p": urtq_spec.format_urtq_name(rate)}, {"p": _dense(5120, 2304)}, {}, True, 1, **PQX) == (
            layout.disk_bytes, (layout.resident_bytes,))


def test_bf16_scale_urtq1_loads_and_legacy_rtq1_is_refused(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _load(_publish(tmp_path / "b", {Q: urtq(4, dtype=torch.bfloat16)}))
    with pytest.raises(ValueError, match="invalid codebook"):
        load_and_validate_checkpoint(_publish(tmp_path / "a", {Q: urtq(4.5), V: rtq1()}))


def test_native_and_bf16_leaf_releases_load(tmp_path):
    bf16 = pinned_leaf(dict(quant_format="bf16"), {"weight": torch.ones(16, 32, dtype=torch.bfloat16)}, 512)
    (tmp_path / "mixed").mkdir()
    (tmp_path / "native_only").mkdir()
    _load(_publish(tmp_path / "mixed", {Q: urtq(4), K: _native_fp8(), V: _native_fp8_block(),
                                        "model.layers.0.mlp.down_proj": bf16}))
    native_out = _publish(tmp_path / "native_only", {K: _native_fp8(), V: _native_fp8_block(),
                                                     "model.layers.0.mlp.down_proj": bf16})
    assert json.loads((native_out / "config.json").read_text())["quantization_config"]["codebook"] == "none"
    _load(native_out)


def test_moe_release_loads(tmp_path):
    leaves = {f"{EXPERTS}.{e}.{p}": urtq(4, k=32, n=16) if p != "down_proj" else urtq(4, k=16, n=32)
              for e in (0, 1) for p in ("gate_proj", "up_proj", "down_proj")}
    _load(_publish(tmp_path, leaves))


def test_zstd_sidecar_round_trips_byte_for_byte(tmp_path):
    out = _publish(tmp_path, {Q: urtq(4)})
    raw = zstandard.ZstdDecompressor().decompress((out / "quantization_config.json.zst").read_bytes())
    sidecar = json.loads(raw)
    assert sidecar == read_pqx_sidecar(out) and sidecar["quant_method"] == "pqx"
    assert json.loads((out / "config.json").read_text())["quantization_config"] == {
        k: v for k, v in sidecar.items() if k not in ("leaf_defaults", "leaf_overrides", "tensor_storage")}


# R1 P1-10: residency from the pinned runtime contract, and the live census gate.
import pytest  # noqa: E402
from vllm_pqx import runtime_contract as rc  # noqa: E402

from prismaquant import pqx_runtime  # noqa: E402
from prismaquant.pact_v2_binder import PQX_RUNTIME, urtq1_moe_plan_tables, pqx_cohorts, validate_pqx_assignment  # noqa: E402

PQX = dict(compat_profile="extended", runtime=PQX_RUNTIME)


def _dense(k, n, **extra):
    return dict(structure="dense", in_features=k, out_features=n, **extra)


def test_the_pinned_contract_is_verified_before_use(monkeypatch):
    assert pqx_runtime.contract() is rc
    tampered = dict(rc.URTQ1_RUNTIME_CONTRACT, abi_version=2)
    monkeypatch.setattr(rc, "URTQ1_RUNTIME_CONTRACT", tampered)
    with pytest.raises(ValueError, match="differs from the pin"):
        pqx_runtime.contract()


def test_another_source_with_the_pinned_contract_is_refused(tmp_path, monkeypatch):
    """Two commits of 0.3.1 publish one contract. The digest covers each Python file of the imported package, and nothing that a run adds."""
    import shutil

    folder = tmp_path / "vllm_pqx"
    shutil.copytree(Path(rc.__file__).parent, folder, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(rc, "__file__", str(folder / "runtime_contract.py"))
    assert pqx_runtime.identity() == pqx_runtime.PIN
    changed = tmp_path / "changed"
    shutil.copytree(folder, changed)
    (changed / "config.py").write_bytes((changed / "config.py").read_bytes() + b"\n")
    monkeypatch.setattr(rc, "__file__", str(changed / "runtime_contract.py"))
    root = torch.nn.Module()
    for check, args in ((pqx_runtime.contract, ()), (pqx_runtime.census, (root,)),
                        (pqx_runtime.resident_bytes_by_device, (root,)), (pqx_runtime.require_activation_precision_contract, ())):
        with pytest.raises(ValueError, match="the installed package is not the source of commit"):
            check(*args)


def test_the_architecture_document_names_the_pins():
    text = (Path(__file__).resolve().parents[1] / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    pins = pqx_runtime.PIN, pqx_runtime.PIN_V2, pqx_runtime.PIN_MXL1
    assert all(pin[k] in text for pin in pins for k in ("commit", "contract_sha256", "source_sha256"))
    assert pqx_runtime.MXL1_WHEEL_SHA256 in text


def test_the_deepseek_v41_release_declaration_matches_the_pinned_runtime():
    """The runtime publishes the boundary token of each topology, the group leaves and the class. The profile declares the same facts."""
    import json

    release = json.loads((Path(pqx_runtime.__file__).parent / "model_profiles/specs/deepseek_v41.json").read_text())["release"]
    table = pqx_runtime.contract().URTQ1_RUNTIME_CONTRACT
    served = table["models"][release["architecture"]]["topologies"]
    kinds = dict(tp1="tp1", tp2="tp", ep2="ep", pp2="pp")
    assert set(release["moe_boundaries"]) == set(kinds) and all(kinds[t] in served[token] for t, token in release["moe_boundaries"].items())
    assert "tp" not in served["moe_reference_boundaries"]
    grouped = table["grouped_linear"]
    assert (grouped["leaves"], grouped["tensor_parallel"], grouped["activation_formats"]) == ("<projection>.g<group>", "whole_groups", ("bf16",))
    assert "nvme" in table["models"][release["architecture"]]["engram_rows"]


def test_native_fp8_prices_match_the_activation_bits_that_the_runtime_publishes():
    """A native leaf carries no activation field, so its price must be the activation that the reader gives an undeclared leaf."""
    from prismaquant.format_registry import get_format
    from prismaquant.pqx_native_encode import synthesize_pqx_native_format

    priced = {"channel": get_format("FP8_E4M3"), "block": synthesize_pqx_native_format("FP8_E4M3_BLOCK")}
    table = pqx_runtime.contract().URTQ1_RUNTIME_CONTRACT
    assert table["native_dispatch"]["undeclared_dense_prefill_min_activation_bits"] == {k: f.act_bits or 16 for k, f in priced.items()}
    assert table["activation_precision"]["capability_token_scope"] == "urtq1_leaves"
    assert table["activation_precision"]["heads_and_routed_experts"] == "a16_only"


def test_plain_pure_and_fp32_bias_leaves_match_the_contract():
    units = {"bf16": _dense(64, 32), "a": _dense(64, 32, has_bias=True, bias_dtype="FP32")}
    assert validate_pqx_assignment({"bf16": "BF16"}, units, {}, True, 1, **PQX)[1] == (2 * 64 * 32,)
    wire, resident = validate_pqx_assignment({"a": "URTQ1_KA4_M0000"}, units, {}, True, 1, **PQX)
    assert resident == (rc.urtq1_leaf_bytes(64, 32, 8, bias_itemsize=4),) == (64 * 32 * 8 // 16 + 2 * 96 + 4 * 32,)
    assert wire == rc.urtq1_leaf_bytes(64, 32, 8, bias_itemsize=4, wire=True)


def test_mixed_stacks_price_urtq1_native_fp8_and_bf16_and_refuse_legacy_codecs():
    q, k, v = "l0.q_proj", "l0.k_proj", "l0.v_proj"
    units = {n: _dense(128, 128) for n in (q, k, v)}
    stack = ((q, k, v),)
    urtq_leaf = rc.urtq1_leaf_bytes(128, 128, 8)
    fp8_leaf = 128 * 128 + 4 * 128
    bf16_leaf = 2 * 128 * 128
    mixed = {q: "URTQ1_KA4_M0000", k: "FP8_E4M3", v: "BF16"}
    assert validate_pqx_assignment(mixed, units, {}, True, 1, fused=stack, **PQX)[1] == (urtq_leaf + fp8_leaf + bf16_leaf,)
    plain = {q: "URTQ1_KA4_M0000", k: "BF16", v: "URTQ1_KA4_M0000"}
    assert validate_pqx_assignment(plain, units, {}, True, 1, fused=stack, **PQX)[1] == (2 * urtq_leaf + bf16_leaf,)
    assert pqx_runtime.stacked_admitted(("urtq1", "fp8_e4m3", "bf16"))
    assert pqx_runtime.stacked_admitted(("urtq1", "bf16", "urtq1"))
    for legacy in (("urtq1", "rtq1", "urtq1"), ("urtq1", "mul1", "urtq1"), ("rtq1", "bf16")):
        assert not pqx_runtime.stacked_admitted(legacy)
    assert not hasattr(pqx_runtime, "legacy_leaf_marker_bytes")
    assert not hasattr(pqx_runtime, "legacy_rescale_bytes")
    policy = dict(PQX, must_understand=["extended_half_rates"])
    with pytest.raises(ValueError, match="legacy format"):
        validate_pqx_assignment({q: "URTQ1_KA4_M0000", k: "EXL3_EXT_KA4_MAAAA", v: "URTQ1_KA4_M0000"},
                                units, {}, True, 1, fused=stack, **policy)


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
    tables = urtq1_moe_plan_tables(units, roles, True, 2, PQX_RUNTIME)
    assert dict(tables["L0"]) == {("table", 0, "urtq1_moe_plan:L0"): (0, (rc.urtq1_moe_table_bytes(2, 3, 2), 0))}
    assert rc.urtq1_moe_table_bytes(0, 3, 2) == 0 and pqx_runtime.moe_table_bytes(0, 3, 2) == 0
    expert = "L0.experts.0.down_proj"  # down: K = 32, N = 64
    _, resident = validate_pqx_assignment({expert: "URTQ1_KA4_M0000"}, units, roles, True, 2, **PQX)
    planes = (32 * 64 * 8 // 16, 2 * 32, 2 * 64)
    assert resident == (sum(map(rc.aligned_slab_slot, planes)), 0)
    assert rc.urtq1_moe_slab_bytes(planes) == resident[0]  # one exact slab: 0 B base slack


def test_a_hybrid_moe_layer_prices_exactly_the_runtime_slab_inventory():
    """URTQ1 K4 expert beside native FP8_E4M3 expert, two gated experts, K = N = 128, one rank. The clean-room runtime
    puts URTQ1 routed planes in one exact slab (0 B base slack) plus Bucket A/B MoE tables (77,100 B exact) and refuses
    legacy EXL3 leaves on both routed and dense paths."""
    units, roles = _experts("L0", 2, 128, 128)
    assignment = {n: "URTQ1_KA4_M0000" if ".experts.0." in n else "FP8_E4M3" for n in units}
    policy = dict(PQX, must_understand=["native_fp8_fp4"])
    _, resident = validate_pqx_assignment(assignment, units, roles, True, 1, include_moe_tables=True, **policy)
    urtq_planes = [b for _ in range(3) for b in (8192, 256, 256)]
    fp8_bytes = 3 * (128 * 128 + 4 * 128)
    runtime = (rc.urtq1_moe_slab_bytes(urtq_planes) + rc.urtq1_moe_table_bytes(1, 3, 2)
               + fp8_bytes + rc.native_fp_moe_table_bytes(1, 2))
    assert runtime == 77100 and resident[0] == runtime  # 0 B against the runtime inventory
    with pytest.raises(ValueError, match="legacy format"):
        validate_pqx_assignment({n: "EXL3_K3" if n.endswith("down_proj") else "URTQ1_KA4_M0000" for n in units},
                                units, roles, True, 1, **PQX)
    linear = {"L0.dense.down_proj": _dense(128, 128)}
    with pytest.raises(ValueError, match="legacy format"):
        validate_pqx_assignment({"L0.dense.down_proj": "EXL3_K3"}, linear, {}, True, 1, **PQX)


def test_large_moe_layers_exceeding_128mib_price_exactly_with_one_slab():
    """One exact slab per MoE layer unblocks >128 MiB layers (Qwen4-35B ~403 MiB, DSV4.1-763B ~6.3 GiB) at 0 B delta."""
    # Qwen4-35B routed layer: E=256, H=2048, I=512
    units, roles = _experts("L_qwen4", 256, 2048, 512)
    tables = urtq1_moe_plan_tables(units, roles, True, 1, PQX_RUNTIME)
    (_, (tbl_bytes,)), = dict(tables["L_qwen4"]).values()
    assert tbl_bytes == rc.urtq1_moe_table_bytes(256, 3, 256)
    assignment = {n: "URTQ1_KA4_M0000" for n in units}
    _, resident = validate_pqx_assignment(assignment, units, roles, True, 1, **PQX)
    planes = [b for n in sorted(units) for b in (2048 * 512 * 8 // 16, 2 * units[n]["in_features"], 2 * units[n]["out_features"])]
    assert rc.urtq1_moe_slab_bytes(planes) > 128 * 1024 * 1024
    assert resident[0] + tbl_bytes == rc.urtq1_moe_slab_bytes(planes) + tbl_bytes

    # DSV4.1-763B routed layer: E=384, H=5120, I=2304 (~6.3 GiB/layer)
    d_units, d_roles = _experts("L_dsv41", 384, 5120, 2304)
    d_tables = urtq1_moe_plan_tables(d_units, d_roles, True, 1, PQX_RUNTIME)
    (_, (d_tbl_bytes,)), = dict(d_tables["L_dsv41"]).values()
    assert d_tbl_bytes == rc.urtq1_moe_table_bytes(384, 3, 384)
    d_assignment = {n: "URTQ1_KA4_M0000" for n in d_units}
    _, d_resident = validate_pqx_assignment(d_assignment, d_units, d_roles, True, 1, **PQX)
    d_planes = [b for n in sorted(d_units) for b in (5120 * 2304 * 8 // 16, 2 * d_units[n]["in_features"], 2 * d_units[n]["out_features"])]
    assert rc.urtq1_moe_slab_bytes(d_planes) > 6 * 1024 * 1024 * 1024
    assert d_resident[0] + d_tbl_bytes == rc.urtq1_moe_slab_bytes(d_planes) + d_tbl_bytes


def test_live_census_gate_is_exact_and_checks_reserved_delta():
    root = torch.nn.Module()
    root.layer = torch.nn.Module()
    root.layer.register_buffer("trellis", torch.zeros(64, dtype=torch.int16))
    root.layer.register_buffer("su", torch.zeros(16, dtype=torch.float16))
    root.layer.alias = torch.nn.Module()
    root.layer.alias.register_buffer("view", root.layer.su[:8])  # shared storage counts once
    root.layer._pqx_routes = (("urtq1", "native"),)
    resident, routes = pqx_runtime.census(root)
    assert resident == 128 + 32 and routes == {"urtq1": {"native": 1, "fallback": 0, "plain": 0}}
    pqx_runtime.require_census(resident, routes, 160, urtq_selected=True,
                               reserved_bytes=2 * 1024 * 1024, allocated_bytes=160,
                               max_reserved_delta_bytes=2 * 1024 * 1024)
    with pytest.raises(ValueError, match="reserved delta"):
        pqx_runtime.require_census(resident, routes, 160, urtq_selected=True,
                                   reserved_bytes=4 * 1024 * 1024, allocated_bytes=160,
                                   max_reserved_delta_bytes=2 * 1024 * 1024)
    with pytest.raises(ValueError, match="below live resident_bytes"):
        pqx_runtime.require_census(resident, routes, 160, urtq_selected=True,
                                   reserved_bytes=2 * 1024 * 1024, allocated_bytes=128,
                                   max_reserved_delta_bytes=2 * 1024 * 1024)
    with pytest.raises(ValueError, match="resident delta 1 B"):
        pqx_runtime.require_census(resident + 1, routes, 160, urtq_selected=True)
    with pytest.raises(ValueError, match="fallback"):
        pqx_runtime.require_census(resident, {"urtq1": {"native": 1, "fallback": 1, "plain": 0}}, 160,
                                   urtq_selected=True)
    with pytest.raises(ValueError, match="no native URTQ1 route"):
        pqx_runtime.require_census(resident, {}, 160, urtq_selected=True)


def test_live_census_filters_by_device_for_cpu_offloaded_embed_tokens():
    """Astra P1 #1: census(root, device='cuda') excludes CPU-offloaded embed_tokens during 0 B GPU reconciliation."""
    from types import SimpleNamespace
    from vllm_pqx import ops

    class _FakeStorage:
        def __init__(self, ptr, size):
            self._ptr, self._size = ptr, size

        def data_ptr(self):
            return self._ptr

        def nbytes(self):
            return self._size

    class _FakeDeviceTensor:
        def __init__(self, dev, ptr, size):
            self.device = torch.device(dev)
            self._storage = _FakeStorage(ptr, size)

        def untyped_storage(self):
            return self._storage

    gpu_weight = _FakeDeviceTensor("cuda:0", 0x1000, 256)
    gpu_alias = _FakeDeviceTensor("cuda:0", 0x1000, 256)  # shared storage deduplicated once
    root = torch.nn.Module()
    root.body = torch.nn.Module()
    root.body._pqx_urtq1_plans = (SimpleNamespace(plan=SimpleNamespace(resident_tensors=lambda: (gpu_weight, gpu_alias))),)
    root.body._pqx_routes = (("urtq1", "native"),)
    root.embed_tokens = torch.nn.Module()
    root.embed_tokens.register_parameter("weight", torch.nn.Parameter(torch.zeros(64, dtype=torch.bfloat16), requires_grad=False))

    total_bytes, routes = pqx_runtime.census(root)
    assert total_bytes == 256 + 128 and routes == {"urtq1": {"native": 1, "fallback": 0, "plain": 0}}
    assert pqx_runtime.census(root, device="cuda")[0] == 256
    assert pqx_runtime.census(root, device="cuda:0")[0] == 256
    assert pqx_runtime.census(root, device="cuda:1")[0] == 0
    assert pqx_runtime.census(root, device="cpu")[0] == 128
    assert pqx_runtime.resident_bytes_by_device(root) == {"cuda:0": 256, "cpu": 128} == ops.resident_bytes_by_device(root)


def test_a_sharded_release_keeps_each_leaf_whole_for_stage4_and_the_reader(tmp_path):
    """R2 #9: K = 2048, N = 1024 at 1 MiB shards. The 1,048,576 B trellis fills a shard and its scales and marker stay
    in it, so both Stage 4 fit arms enter that shard, and the pinned reader loads the sharded release."""
    from prismaquant.pqx_qad import fit_selected_and_uniform_arms

    out = tmp_path / "release"
    compile_pqx_release(out, {Q: urtq(4, k=2048, n=1024)}, config=CONFIG, private=PRIVATE, sidecar_compression="zstd",
                        passthrough={"model.norm.weight": torch.ones(32, dtype=torch.bfloat16)}, shard_size_mb=1)
    index, = out.glob("*.index.json")
    weight_map = json.loads(index.read_text())["weight_map"]
    assert len(set(weight_map.values())) == 2  # The leaf alone, the norm in the other shard.
    shard, = {weight_map[f"{Q}.{s}"] for s in ("ext.trellis", "su", "sv", "urtq1")}
    _load(out)
    r_v = torch.full((1024,), 1.125)
    arms = {name: (out / shard, tmp_path / f"{name}.safetensors", {Q: r_v}, {Q: (2048, 1024)})
            for name in ("selected", "control")}
    receipts = fit_selected_and_uniform_arms(arms)
    assert all(r.updated_tensors == (f"{Q}.sv",) or set(r.updated_tensors) == {f"{Q}.sv"} for r in receipts.values())


def test_malformed_urtq1_descriptors_rejected_by_both_producer_and_pinned_reader(tmp_path):
    """R1 P0-1: every malformed URTQ1 descriptor or duplicate token list rejected by vllm-pqx is also refused by producer."""
    import copy
    from prismaquant.pqx_compile import read_checkpoint_headers
    from prismaquant.urtq_spec import validate_pqx_1_0

    out = _publish(tmp_path, {Q: urtq(2)})
    cfg = json.loads((out / "config.json").read_text())
    sidecar = read_pqx_sidecar(out)
    shards, markers, _, _ = read_checkpoint_headers(out)
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == ["custom_rotation", "urtq1"]
    _load(out)

    def _leaf_desc(s):
        ov = s.setdefault("leaf_overrides", {})
        return ov[Q] if Q in ov else s["leaf_defaults"]

    cases = {
        "bool_block_size": lambda c, s: _leaf_desc(s)["rotation"].__setitem__("block_size", False),
        "float_block_size": lambda c, s: _leaf_desc(s)["rotation"].__setitem__("block_size", 0.0),
        "null_logical_shape": lambda c, s: s.setdefault("leaf_overrides", {}).setdefault(Q, {}).__setitem__("logical_shape", None),
        "float_tile_words": lambda c, s: _leaf_desc(s).__setitem__("tile_words", 32.0),
        "null_compute_hint": lambda c, s: _leaf_desc(s).__setitem__("compute_hint", None),
        "list_compute_hint": lambda c, s: _leaf_desc(s).__setitem__("compute_hint", []),
        "duplicate_tokens": lambda c, s: (
            c["quantization_config"].__setitem__("must_understand", ["urtq1", "custom_rotation", "urtq1"]),
            s.__setitem__("must_understand", ["urtq1", "custom_rotation", "urtq1"]),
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


def test_expert_name_grammar_parity_between_producer_and_pinned_reader(tmp_path):
    """P1 #3: producer and pinned reader agree on rejecting bare gate/up/down and deriving tokens on root experts."""
    import copy
    from prismaquant.pqx_compile import read_checkpoint_headers
    from prismaquant.urtq_spec import validate_pqx_1_0

    # 1. Root-level mixed-rate experts.<n>.gate_proj derives per_expert_mixed_k and loads cleanly in vllm-pqx.
    (tmp_path / "root_mixed").mkdir()
    root_dir = _publish(
        tmp_path / "root_mixed",
        {
            "experts.0.gate_proj": urtq(4),
            "experts.0.up_proj": urtq(4),
            "experts.1.gate_proj": urtq(3),
            "experts.1.up_proj": urtq(3),
        },
    )
    cfg = json.loads((root_dir / "config.json").read_text())
    sidecar = read_pqx_sidecar(root_dir)
    shards, markers, _, _ = read_checkpoint_headers(root_dir)
    assert "per_expert_mixed_k" in cfg["quantization_config"]["must_understand"]
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == cfg["quantization_config"]["must_understand"]
    _load(root_dir)

    # Removing per_expert_mixed_k is refused by both producer and pinned reader.
    stripped = [t for t in cfg["quantization_config"]["must_understand"] if t != "per_expert_mixed_k"]
    bad_dir = tmp_path / "root_missing_token"
    bad_dir.mkdir()
    (bad_dir / "model.safetensors").symlink_to(root_dir / "model.safetensors")
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["quantization_config"]["must_understand"] = stripped
    bad_sidecar = {**sidecar, "must_understand": stripped}
    (bad_dir / "config.json").write_text(json.dumps(bad_cfg))
    (bad_dir / "quantization_config.json.zst").write_bytes(
        zstandard.ZstdCompressor().compress(json.dumps(bad_sidecar, separators=(",", ":")).encode())
    )
    with pytest.raises(ValueError, match="must_understand"):
        validate_pqx_1_0(bad_cfg, bad_sidecar, shards, markers)
    with pytest.raises(ValueError, match="per_expert_mixed_k"):
        load_and_validate_checkpoint(bad_dir)

    # 2. Bare projection leaf name model.layers.0.mlp.experts.0.gate is refused by both producer and reader.
    (tmp_path / "bare_gate").mkdir()
    with pytest.raises(ValueError, match="unrecognized MoE projection"):
        _publish(tmp_path / "bare_gate", {"model.layers.0.mlp.experts.0.gate": urtq(4)})
    bare_dir = tmp_path / "bare_gate_wire"
    bare_dir.mkdir()
    from safetensors.torch import save_file
    leaf = urtq(4)
    save_file({f"model.layers.0.mlp.experts.0.gate.{k}": v for k, v in leaf.tensors.items()},
              str(bare_dir / "model.safetensors"))
    bare_cfg = dict(CONFIG, quantization_config=dict(
        quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", codebook="urtq1_cubic",
        must_understand=["custom_rotation", "urtq1"], bits=4.0,
    ))
    bare_sidecar = dict(bare_cfg["quantization_config"], leaf_defaults=leaf.descriptor, leaf_overrides={})
    (bare_dir / "config.json").write_text(json.dumps(bare_cfg))
    (bare_dir / "quantization_config.json.zst").write_bytes(
        zstandard.ZstdCompressor().compress(json.dumps(bare_sidecar, separators=(",", ":")).encode())
    )
    b_shards, b_markers, _, _ = read_checkpoint_headers(bare_dir)
    with pytest.raises(ValueError, match="unrecognized MoE projection"):
        validate_pqx_1_0(bare_cfg, bare_sidecar, b_shards, b_markers)
    with pytest.raises(ValueError, match="unknown expert projection"):
        load_and_validate_checkpoint(bare_dir)

    # 3. Duplicate canonical projection aliases (experts.0.down_proj at K4 + experts.0.w2 at K3) never slip past
    # producer validation without per_expert_mixed_k: producer fails closed on duplicate MoE projection, and the
    # reader refuses the wire checkpoint when per_expert_mixed_k is absent.
    (tmp_path / "dup_alias").mkdir()
    with pytest.raises(ValueError, match="duplicate MoE projection"):
        _publish(tmp_path / "dup_alias", {"experts.0.down_proj": urtq(4), "experts.0.w2": urtq(3)})
    dup_dir = tmp_path / "dup_alias_wire"
    dup_dir.mkdir()
    leaf4, leaf3 = urtq(4), urtq(3)
    save_file(
        {f"experts.0.down_proj.{k}": v for k, v in leaf4.tensors.items()}
        | {f"experts.0.w2.{k}": v for k, v in leaf3.tensors.items()},
        str(dup_dir / "model.safetensors"),
    )
    dup_cfg = dict(CONFIG, quantization_config=dict(
        quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", codebook="urtq1_cubic",
        must_understand=["custom_rotation", "urtq1"], bits=3.5,
    ))
    dup_sidecar = dict(
        dup_cfg["quantization_config"],
        leaf_defaults=leaf4.descriptor,
        leaf_overrides={"experts.0.w2": leaf3.descriptor},
    )
    (dup_dir / "config.json").write_text(json.dumps(dup_cfg))
    (dup_dir / "quantization_config.json.zst").write_bytes(
        zstandard.ZstdCompressor().compress(json.dumps(dup_sidecar, separators=(",", ":")).encode())
    )
    d_shards, d_markers, _, _ = read_checkpoint_headers(dup_dir)
    with pytest.raises(ValueError, match="duplicate MoE projection"):
        validate_pqx_1_0(dup_cfg, dup_sidecar, d_shards, d_markers)
    with pytest.raises(ValueError, match="per_expert_mixed_k"):
        load_and_validate_checkpoint(dup_dir)


def test_pqx_promotion_uses_exact_runtime_bias_dtype_bytes_on_64x32_k4_fp32_fixture(tmp_path):
    """R3 P1 #2: promotion reuses binder runtime-aware accounting (1,348 B for 64x32 K4 FP32-bias, not 1,284 B)."""
    from prismaquant import pact_v2_promotion as promotion
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
    from prismaquant.layer_config import LAYER_CONFIG_META_KEY
    from prismaquant.pact_v2_binder import (
        PQX_BYTE_SCOPE,
        pqx_assignment_payload_bytes,
        pqx_schedule_info,
    )

    # 1. Exact 64x32 K4 FP32-bias fixture matches binder wire bytes (1,348 B) and native BF16+FP32-bias (4,224 B).
    single_units = {"a": _dense(64, 32, has_bias=True, bias_dtype="FP32")}
    binder_wire, binder_res = validate_pqx_assignment({"a": "URTQ1_KA4_M0000"}, single_units, {}, True, 1, **PQX)
    assert binder_wire == rc.urtq1_leaf_bytes(64, 32, 8, bias_itemsize=4, wire=True) == 1348
    single_sched = dict(
        lane="pqx", byte_scope=PQX_BYTE_SCOPE, units=single_units, gated=True,
        blocks=[[dict(assignment={"a": "URTQ1_KA4_M0000"}, loss=1.0, wire_bytes=binder_wire,
                      resident_bytes=list(binder_res), scratch_peak=[0], activation_peak=[0],
                      phase_ms={"capacity": 0}, operators=[])]],
        fixed=dict(fixed_wire=0, fixed_resident=[0]), fixed_wire=0, fixed_resident=[0],
        compat_profile="extended", runtime=PQX_RUNTIME,
    )
    assert pqx_assignment_payload_bytes({"a": "URTQ1_KA4_M0000"}, pqx_schedule_info(single_sched, verify_options=True)) == 1348
    bf16_wire, bf16_res = validate_pqx_assignment({"a": "BF16"}, single_units, {}, True, 1, **PQX)
    assert bf16_wire == 2 * 64 * 32 + 4 * 32 == 4224 and bf16_res == (4224,)

    def _run_case(case_dir, bias_dtype, expected_k4_wire):
        case_dir.mkdir()
        menu = ["URTQ1_KA3_M0000", "URTQ1_KA3_MAAAA", "URTQ1_KA4_M0000"]
        units = {
            "a": _dense(64, 32, has_bias=True, bias_dtype=bias_dtype),
            "b": _dense(64, 32, has_bias=True, bias_dtype=bias_dtype),
        }
        blocks = []
        for layer in units:
            opts = []
            for fmt in menu:
                w, r = validate_pqx_assignment({layer: fmt}, units, {}, True, 1, **PQX)
                opts.append(dict(
                    assignment={layer: fmt}, loss=1.0, wire_bytes=w, resident_bytes=list(r),
                    scratch_peak=[0], activation_peak=[0], phase_ms={"capacity": 0}, operators=[],
                ))
            blocks.append(opts)
        sched_doc = dict(
            lane="pqx", byte_scope=PQX_BYTE_SCOPE, units=units, gated=True, blocks=blocks,
            fixed=dict(fixed_wire=0, fixed_resident=[0]), fixed_wire=0, fixed_resident=[0],
            compat_profile="extended", runtime=PQX_RUNTIME,
        )
        info = pqx_schedule_info(sched_doc, verify_options=True)
        k4_single = validate_pqx_assignment({"a": "URTQ1_KA4_M0000"}, units, {}, True, 1, **PQX)[0]
        assert k4_single == expected_k4_wire
        selected_assignment = {"a": "URTQ1_KA4_M0000", "b": "URTQ1_KA3_MAAAA"}
        ctrl_assignment = {"a": "URTQ1_KA3_MAAAA", "b": "URTQ1_KA3_MAAAA"}
        upper_assignment = {"a": "URTQ1_KA4_M0000", "b": "URTQ1_KA4_M0000"}
        sel_wire = pqx_assignment_payload_bytes(selected_assignment, info)
        ctrl_wire = pqx_assignment_payload_bytes(ctrl_assignment, info)
        upper_wire = pqx_assignment_payload_bytes(upper_assignment, info)
        _, sel_res = validate_pqx_assignment(selected_assignment, units, {}, True, 1, **PQX)
        assert upper_wire == 2 * expected_k4_wire

        sched_path = case_dir / "schedule.json"
        sched_raw = codec.encoded(sched_doc)
        sched_path.write_bytes(sched_raw)
        sched_sha = bytes_sha256hex(sched_raw)

        point = dict(
            assignment=selected_assignment, assignment_sha256=codec.sha256(selected_assignment),
            wire_bytes=sel_wire, resident_by_rank=list(sel_res), placement_by_rank=list(sel_res),
        )
        point["point_id"] = codec.sha256(point)
        frontier_path = case_dir / "frontier.json"
        frontier_raw = codec.encoded(dict(
            schema="prismaquant.pact_frontier.v2", status="complete", scope_digest=info.scope_digest,
            schedule_sha256=sched_sha, byte_scope=promotion.PQX_PAYLOAD_BPP_SCOPE,
            caps={"resident": [sel_res[0] + 64], "placement": [sel_res[0] + 64]}, points=[point],
        ))
        frontier_path.write_bytes(frontier_raw)
        frontier_sha = bytes_sha256hex(frontier_raw)

        stamp = dict(
            frontier_sha256=frontier_sha, point_id=point["point_id"],
            assignment_sha256=point["assignment_sha256"], scope_digest=info.scope_digest,
        )
        proposal = selected_assignment | {LAYER_CONFIG_META_KEY: dict(
            selection_status="proposal", research_only=True, certifies_placement=False, certifies_p95=False,
            prefill_frontier_replay=stamp | dict(
                schema="prismaquant.prefill_frontier.replay.v1", selection_status="proposal",
                time_claim="operator_sum_proposal", schedule_sha256=sched_sha,
            ),
        )}
        proposal_path = case_dir / "proposal.json"
        proposal_raw = codec.encoded(proposal)
        proposal_path.write_bytes(proposal_raw)
        proposal_sha = bytes_sha256hex(proposal_raw)

        pin = pqx_runtime.PIN
        receipt_doc = stamp | dict(
            proposal_config_sha256=proposal_sha, schema=promotion.PQX_SERVED_VALIDATION_SCHEMA,
            exported_wire_sha256="3" * 64, runtime_contract_sha256=pin["contract_sha256"],
            serve_mode="resident", teacher_logits_sha256="5" * 64, eval_window_count=8,
            payload_bpp=3.75, full_vocab_kl_mean=0.031, full_vocab_kl_stderr=0.002, ppl=7.5,
            kl_tail=dict(kl_p95=0.08, kl_p99=0.12, kl_max=0.16),
            live_resident_bytes=list(sel_res), solver_resident_by_rank=list(sel_res),
            resident_cap_bytes=[sel_res[0] + 64], native_dispatches=2, fallback_dispatches=0, verdict="pass",
            pqx=dict(
                lane="pqx", byte_population=promotion.PQX_PAYLOAD_BPP_SCOPE,
                runtime={k: pin[k] for k in ("package", "commit", "contract_sha256")} | {
                    "wheel_sha256": pqx_runtime.APPROVED_WHEELS[pin["commit"]]["cuda-aarch64"]},
                fit_draw_sha256="7" * 64, eval_draw_sha256="8" * 64, draws_disjoint=True,
                gate_scope=pqx_runtime.GATE_SCOPE, route_census={"urtq1": dict(native=2, fallback=0, plain=0)},
                allocator_census=dict(scope=pqx_runtime.ALLOCATOR_CENSUS_SCOPE, allocated_by_rank=list(sel_res),
                                      reserved_by_rank=list(sel_res), max_reserved_delta_bytes=0),
                unit_shapes={k: [64, 32, True, bias_dtype] for k in units},
                allowed_formats=menu, fixed_payload_bytes=0,
                selected=dict(
                    fitted=True, reloaded=True, payload_bytes=sel_wire, artifact_sha256="3" * 64,
                    assignment_sha256=point["assignment_sha256"], nll=2.0, ppl=7.5, kl=0.031, kl_max=0.16,
                ),
                control=dict(
                    fitted=True, reloaded=True, payload_bytes=ctrl_wire, artifact_sha256="9" * 64,
                    assignment_sha256=codec.sha256(ctrl_assignment), uniform_format="URTQ1_KA3_MAAAA",
                    assignment=ctrl_assignment, next_rung_format="URTQ1_KA4_M0000",
                    next_rung_payload_bytes=upper_wire, nll=2.01, ppl=7.6, kl=0.032, kl_max=0.17,
                ),
                upper_control=dict(
                    fitted=True, reloaded=True, payload_bytes=upper_wire, artifact_sha256="a" * 64,
                    assignment_sha256=codec.sha256(upper_assignment), uniform_format="URTQ1_KA4_M0000",
                    assignment=upper_assignment, nll=1.95, ppl=7.3, kl=0.025, kl_max=0.14,
                ),
            ),
        )
        receipt_path = case_dir / "receipt.json"
        receipt_raw = codec.encoded(receipt_doc)
        receipt_path.write_bytes(receipt_raw)
        common = dict(
            proposal_config=proposal_path, proposal_config_sha256=proposal_sha,
            served_validation_receipt=receipt_path, served_validation_receipt_sha256=bytes_sha256hex(receipt_raw),
            frontier=frontier_path, frontier_sha256=frontier_sha,
            schedule=sched_path, schedule_sha256=sched_sha,
            expected_teacher_sha256="5" * 64,
            expected_exported_wire_sha256="3" * 64, output=case_dir / "validated.json",
        )
        out = promotion.admit_served_pact_v2_proposal(**common)
        parsed = promotion.validated_pact_v2_receipt(json.loads(out.read_bytes()))
        assert parsed is not None and parsed.pqx["selected"]["payload_bytes"] == sel_wire
        return receipt_doc, common, sel_wire, ctrl_wire, upper_wire

    # 2. End-to-end promotion succeeds for FP32 (1,348 B/leaf), BF16 (1,284 B/leaf), and FP16 (1,284 B/leaf) biases.
    fp32_rcpt, fp32_args, sel_wire, ctrl_wire, upper_wire = _run_case(tmp_path / "fp32", "FP32", 1348)
    _run_case(tmp_path / "bf16", "BF16", 1284)
    _run_case(tmp_path / "fp16", "FP16", 1284)

    # 3. Stale 2-byte bias accounting (-64 B/leaf, i.e. 1,284 B instead of 1,348 B) fails closed on FP32 schedule.
    import copy
    stale = copy.deepcopy(fp32_rcpt)
    stale["pqx"]["selected"]["payload_bytes"] = sel_wire - 128
    stale["pqx"]["control"]["payload_bytes"] = ctrl_wire - 128
    stale["pqx"]["control"]["next_rung_payload_bytes"] = upper_wire - 128
    stale["pqx"]["upper_control"]["payload_bytes"] = upper_wire - 128
    stale_path = tmp_path / "fp32" / "stale_receipt.json"
    stale_raw = codec.encoded(stale)
    stale_path.write_bytes(stale_raw)
    with pytest.raises(ValueError, match="does not match derived assignment payload bytes"):
        promotion.admit_served_pact_v2_proposal(
            **(fp32_args | dict(
                served_validation_receipt=stale_path,
                served_validation_receipt_sha256=bytes_sha256hex(stale_raw),
                output=tmp_path / "fp32" / "stale_out.json",
            ))
        )

    # 4. Receipt lying about bias_dtype ("BF16" vs pinned schedule "FP32") fails closed.
    wrong_dtype = copy.deepcopy(fp32_rcpt)
    wrong_dtype["pqx"]["unit_shapes"]["a"] = [64, 32, True, "BF16"]
    wrong_path = tmp_path / "fp32" / "wrong_dtype.json"
    wrong_raw = codec.encoded(wrong_dtype)
    wrong_path.write_bytes(wrong_raw)
    with pytest.raises(ValueError, match="bias_dtype differs from the pinned schedule"):
        promotion.admit_served_pact_v2_proposal(
            **(fp32_args | dict(
                served_validation_receipt=wrong_path,
                served_validation_receipt_sha256=bytes_sha256hex(wrong_raw),
                output=tmp_path / "fp32" / "wrong_dtype_out.json",
            ))
        )


def test_stage_a_contract_without_v2_activation_capability_is_rejected(monkeypatch):
    """P0-3 negative test: a Stage A URTQ1_RUNTIME_CONTRACT (fp16_unquantized, no activation_precision) fails closed."""
    stage_a_contract = {k: v for k, v in rc.URTQ1_RUNTIME_CONTRACT.items() if k != "activation_precision"}
    stage_a_contract["activation_contract"] = "fp16_unquantized"
    later = {"undeclared_dense_prefill_min_activation_bits", "dense_compile_op"}
    stage_a_contract["native_dispatch"] = {k: v for k, v in stage_a_contract["native_dispatch"].items() if k not in later}
    stage_a_digest = pqx_runtime.contract_digest(stage_a_contract)
    assert stage_a_digest != pqx_runtime.PIN["contract_sha256"]
    monkeypatch.setattr(rc, "URTQ1_RUNTIME_CONTRACT", stage_a_contract)
    with pytest.raises(ValueError, match="differs from the pin"):
        pqx_runtime.contract()
    with pytest.raises(ValueError, match="differs from the pin"):
        pqx_runtime.require_activation_precision_contract()
    monkeypatch.setitem(pqx_runtime.PIN, "contract_sha256", stage_a_digest)
    with pytest.raises(ValueError, match="lacks the pinned per-leaf prefill activation capability"):
        pqx_runtime.contract()
    with pytest.raises(ValueError, match="lacks the pinned per-leaf prefill activation capability"):
        pqx_runtime.require_activation_precision_contract()


def test_compiled_zstd_compact_release_round_trips_through_pact_activation_modes_and_both_validators(tmp_path):
    """P1-4 + P0-3 + P2-7 end-to-end: compile_pqx_release (Zstd + compact leaf_defaults) -> pact_activation_modes -> both validators."""
    import hashlib
    from vllm_pqx import spec as vllm_spec
    from prismaquant.pqx_compile import read_checkpoint_headers
    from prismaquant.pact_activation_modes import write_checkpoint

    (tmp_path / "base_wrap").mkdir()
    base = _publish(tmp_path / "base_wrap", {Q: urtq(4), K: urtq(4), V: urtq(4)})
    assert (base / "quantization_config.json.zst").exists()
    base_sums = (base / "SHA256SUMS").read_text()

    out = tmp_path / "act_release"
    modes = {Q: "fp8_e4m3", K: "int8", V: "bf16"}
    write_checkpoint(base, out, modes, verify_runtime=True)

    # 1. Zstd compact sidecar preserved and SHA256SUMS updated without mutating base.
    assert (out / "quantization_config.json.zst").exists()
    assert (base / "SHA256SUMS").read_text() == base_sums
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest

    # 2. PrismaQuant urtq_spec.validate_pqx_1_0 accepts the emitted research checkpoint.
    cfg = json.loads((out / "config.json").read_text())
    qcfg = read_pqx_sidecar(out)
    shards, markers, _, _ = read_checkpoint_headers(out)
    required = urtq_spec.validate_pqx_1_0(cfg, qcfg, shards, markers)
    assert "per_leaf_activation_precision_v2" in required
    assert cfg["quantization_config"]["must_understand"] == required

    # 3. Pinned vllm-pqx reader loads and parses exact per-leaf activation formats.
    spec = load_and_validate_checkpoint(out)
    assert "per_leaf_activation_precision_v2" in spec.must_understand
    assert spec.leaves[Q].activation_format == "fp8_e4m3" and spec.leaves[Q].activation_bits == 8
    assert spec.leaves[K].activation_format == "int8" and spec.leaves[K].activation_bits == 8
    assert spec.leaves[V].activation_format is None and spec.leaves[V].activation_bits == 16

    # 4. Simulated older Stage A reader (lacking v2 token) refuses the checkpoint fail-closed.
    stage_a_supported = vllm_spec.SUPPORTED_TOKENS - {"per_leaf_activation_precision_v2"}
    with pytest.raises(ValueError, match="unsupported must_understand"):
        load_and_validate_checkpoint(out, supported_tokens=stage_a_supported)


def test_single_trellis_expert_projection_and_a16_only_roles_match_vllm_pqx(tmp_path):
    """Astra P1 #2 & P2 #1: single-projection gate_proj omits split_gate_up_k, and lm_head/routed experts refuse low-bit activations."""
    from dataclasses import replace
    from vllm_pqx import ops
    from prismaquant.pact_activation_modes import write_checkpoint

    # P2 #1: gate_proj=URTQ1_K4 + up_proj=BF16 has only one trellis rate -> no split_gate_up_k in producer or reader.
    bf16 = pinned_leaf(dict(quant_format="bf16"), {"weight": torch.ones(16, 32, dtype=torch.bfloat16)}, 512)
    (tmp_path / "single_proj").mkdir()
    single_out = _publish(
        tmp_path / "single_proj",
        {"experts.0.gate_proj": urtq(4), "experts.0.up_proj": bf16},
    )
    single_cfg = json.loads((single_out / "config.json").read_text())
    assert "split_gate_up_k" not in single_cfg["quantization_config"]["must_understand"]
    single_spec = _load(single_out)
    assert "split_gate_up_k" not in single_spec.must_understand

    # P1 #2: low-bit activations on lm_head or routed experts are refused before export (matching vllm_pqx.ops.require_a16_role).
    (tmp_path / "a16_roles").mkdir()
    role_out = tmp_path / "a16_roles" / "release"
    compile_pqx_release(
        role_out,
        {Q: urtq(4), "lm_head": urtq(4), f"{EXPERTS}.0.gate_proj": urtq(4)},
        config=dict(CONFIG, tie_word_embeddings=False),
        private=PRIVATE,
        sidecar_compression="zstd",
        passthrough={"model.norm.weight": torch.ones(32, dtype=torch.bfloat16)},
    )
    with pytest.raises(ValueError, match="A16"):
        write_checkpoint(role_out, tmp_path / "bad_head", {Q: "bf16", "lm_head": "int8", f"{EXPERTS}.0.gate_proj": "bf16"},
                         verify_runtime=True)
    with pytest.raises(ValueError, match="A16"):
        write_checkpoint(role_out, tmp_path / "bad_expert", {Q: "bf16", "lm_head": "bf16", f"{EXPERTS}.0.gate_proj": "fp8_e4m3"},
                         verify_runtime=True)
    # Direct compile_pqx_release with low-bit activation_format on lm_head / routed expert also fails closed.
    low_leaf = urtq(4)
    low_leaf = replace(low_leaf, descriptor=dict(low_leaf.descriptor, activation_format="int8"))
    with pytest.raises(ValueError, match="A16"):
        compile_pqx_release(tmp_path / "bad_pub_head", {"lm_head": low_leaf},
                            config=dict(CONFIG, tie_word_embeddings=False), private=PRIVATE, sidecar_compression="zstd")
    with pytest.raises(ValueError, match="A16"):
        compile_pqx_release(tmp_path / "bad_pub_expert", {f"{EXPERTS}.0.gate_proj": low_leaf},
                            config=CONFIG, private=PRIVATE, sidecar_compression="zstd")
    # Valid A16 on lm_head/expert + low-bit on dense Q passes both producer and vllm_pqx reader + bind-time require_a16_role.
    ok_act = tmp_path / "ok_roles_act"
    write_checkpoint(role_out, ok_act, {Q: "int8", "lm_head": "bf16", f"{EXPERTS}.0.gate_proj": "bf16"}, verify_runtime=True)
    ok_spec = _load(ok_act)
    ops.require_a16_role("lm_head", "output heads", (ok_spec.leaves["lm_head"],))
    ops.require_a16_role(EXPERTS, "routed experts", (ok_spec.leaves[f"{EXPERTS}.0.gate_proj"],))
