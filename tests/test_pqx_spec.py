"""CPU only. One worker and one child use at most 2 GiB. All shards are metadata fixtures."""
import copy
import math
import pickle
import subprocess
import sys

import pytest

from prismaquant import exl3_lane, pqx_spec as ex, format_registry as registry, lane_spec, urtq_lane
from prismaquant.model_profiles.structure import EXPORT_LANES


def test_stdlib_and_lazy_imports():
    subprocess.run([sys.executable, "-S", "-c", """
import sys
before = set(sys.modules)
from prismaquant import exl3_lane, pqx_spec
roots = {m.partition('.')[0] for m in sys.modules.keys() - before}
assert roots <= sys.stdlib_module_names | {'prismaquant'}, roots
assert not any(m.startswith('prismaquant.tessera') for m in sys.modules)
assert exl3_lane.format_lane('EXL3_K1P5') == ('EXL3_MUL1', 'fp16_unquantized', 384)
from prismaquant.pact_campaign_roles import format_lane
assert format_lane('EXL3_K2') == ('EXL3_MUL1', 'fp16_unquantized', 512)
assert 'torch' not in sys.modules and 'tessera' not in sys.modules
"""], check=True)


def test_format_only_lane():
    lane = lane_spec.lane_spec_for_container("pqx")
    assert (lane.id, lane.runtime, lane.quant_methods) == ("pqx", "vllm-pqx", ("pqx", "exl3")) and "pqx" in EXPORT_LANES
    assert not lane.wired_architectures and not lane.served_activation_quantization.executes
    assert lane_spec.lane_plugin("pqx") is urtq_lane
    for hook in ("serving_runtime_pin_path", "load_serving_runtime_pin"):
        assert not hasattr(exl3_lane, hook) and not hasattr(urtq_lane, hook)
        assert lane_spec.single_lane_plugin(hook) is lane_spec.lane_plugin("tessera")
    fmt = "EXL3_K2P5"
    assert registry.format_family_of(fmt).name_prefix == "EXL3_"
    assert registry.rate_axis_format(fmt) and registry.requires_production_render(fmt)
    assert registry.parse_family_rung(fmt) == ("EXL3_MUL1", 640)
    spec = registry.get_format(fmt)
    assert spec.render_owner == "exl3" and spec.memory_bytes_for_shape((257, 129)) == 32004
    assert not spec.producer_eligible and not registry.format_is_producer_eligible(fmt, context_by_unit={})
    assert not registry.output_head_formats(None, None, export_container="pqx")
    with pytest.raises(ValueError, match="encoded exl3_tensors"):
        spec.quantize_dequantize(None)
    # FormatSpec's own lambda defaults do not pickle; its PQX accountant does.
    assert spec == registry.get_format(fmt)
    assert pickle.loads(pickle.dumps(spec.bits_for_shape_fn)) == spec.bits_for_shape_fn
    for name in ("exl3_k4", " EXL3_K4", "Exl3_K4", None):
        assert not exl3_lane.is_exl3_format_name(name)


def test_exact_rates_and_canonical_names():
    names = "1 1P5 2 2P5 3 3P5 4 5 6 7 8".split()
    assert ex.STRICT_Q256_RATES == (256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048)
    for suffix, q in zip(names, ex.STRICT_Q256_RATES, strict=True):
        k = ex.q256_to_rate(q)
        assert ex.rate_to_q256(k) == q
        assert ex.parse_exl3_format_name("EXL3_K" + suffix) == k
        assert ex.format_exl3_name(k) == "EXL3_K" + suffix and type(k) is (float if q % 256 else int)
    assert ex.q256_to_rate(1024) == 4 and type(ex.q256_to_rate(1024)) is int
    for rate in (4, 2.5):
        assert ex.validate_exl3_rate(rate) == rate
    for json_float in (4.0, 1.0, 8.0):
        with pytest.raises(ValueError):
            ex.validate_exl3_rate(json_float)
    for name in ("EXL3_K1.5", "EXL3_K01", "EXL3_K9", "EXL3_K0", "exl3_k2", " EXL3_K2", "EXL3_K4P5"):
        with pytest.raises(ValueError):
            ex.parse_exl3_format_name(name)
    with pytest.raises(ValueError):
        ex.exl3_linear_bytes(1, 1, 1.5, allow_half_bits=False)


@pytest.mark.parametrize("bad", [True, False, 0, -1, math.nan, math.inf, "2", None])
def test_bad_numbers(bad):
    for fn in (ex.format_exl3_name, ex.validate_exl3_rate, ex.rate_to_q256, ex.q256_to_rate,
               lambda x: ex.pqx_ngram_bytes(8, 128, x), lambda x: ex.balance_fp16_scales(x, 1, 1, 2)):
        with pytest.raises(ValueError):
            fn(bad)


def test_exact_storage():
    head = ex.exl3_linear_bytes(2048, 248320, 6)
    assert head.trellis_shape == (128, 15520, 96)
    assert (head.trellis_bytes, head.suh_bytes, head.svh_bytes, head.marker_bytes) == (381419520, 4096, 496640, 4)
    padded = ex.exl3_linear_bytes(129, 257, 2.5, has_bias=True)
    assert (padded.in_pad, padded.out_pad, padded.trellis_shape) == (256, 384, (16, 24, 40))
    assert (padded.bias_bytes, padded.resident_bytes, padded.disk_bytes) == (768, 32768, 32772)
    assert [ex.is_trellis_4k_aligned(128, o, 1.5) for o in (512, 128, 640)] == [True, False, False]
    assert ex.pqx_embedding_bytes(3, 257) == ex.EmbeddingBytes(1542, 1542)
    assert ex.pqx_embedding_bytes(3, 257, mode="streamed") == ex.EmbeddingBytes(1542, 0)
    ring = ex.pqx_embedding_bytes(3, 257, mode="trellis", bits=4)
    assert (ring.trellis_shape, ring.signs_shape, ring.disk_bytes) == ((3, 130), (2, 256), 1804)
    assert ex.pqx_ngram_bytes(1250028, 128, 4) == ex.NgramBytes(33, 66, 82501848, 0)
    for dim in (0, 127, 272):
        with pytest.raises(ValueError):
            ex.pqx_ngram_bytes(2, dim, 4)
    for bits in (1.0, True, 9):
        with pytest.raises(ValueError):
            ex.pqx_embedding_bytes(4, 256, mode="trellis", bits=bits)


def test_scale_interval_and_advisory_hints():
    assert ex.balance_fp16_scales(1, 4, 1, 16) == ex.Fp16Balance(True, 2, "fp16")
    assert ex.balance_fp16_scales(2**-16, 1, 1, 1).alpha == 4
    assert ex.balance_fp16_scales(1, 1, 2**-16, 1).alpha == .25
    assert ex.balance_fp16_scales(2**-32, 1, 1, 1) == ex.Fp16Balance(False, None, "bf16")
    assert ex.balance_fp16_scales(None, None, 1, 2) == ex.Fp16Balance(True, 1, "fp16")
    assert ex.balance_fp16_scales(None, None, None, None) == ex.Fp16Balance(True, 1, "fp16")
    for zero_side in ((None, None, 2**-15, 1), (1, 65520, None, None)):
        assert ex.balance_fp16_scales(*zero_side) == ex.Fp16Balance(False, None, "bf16")
    assert ex.balance_fp16_scales(2**-14, 65504, None, None) == ex.Fp16Balance(True, 1, "fp16")
    with pytest.raises(ValueError):
        ex.balance_fp16_scales(None, None, 2, 1)
    valid = dict(prefill_activation="bf16", decode_activation="int8", out_dtype="fp32")
    assert ex.validate_compute_hint(valid, strict_values=True) == valid
    for unknown in ({"decode_activation": "fp8"}, {"unknown": True}, {"out_dtype": []}):
        assert ex.validate_compute_hint(unknown) == {}
        with pytest.raises(ValueError):
            ex.validate_compute_hint(unknown, strict_values=True)


def test_bidirectional_requirements():
    meta = dict(quant_format="exl3_ext", bits_per_weight=2.5, period16_mask=0x5555)
    tokens = ex.derive_required_must_understand({"q": meta})
    assert tokens == {"period16_mask"} and ex.trellis_tensor_suffix("exl3_ext") == ".ext.trellis"
    with pytest.raises(ValueError, match="rate"):
        ex.resolve_extended_rate(4.0, 0)
    assert ex.trellis_tensor_suffix("mul1") == ".trellis"
    assert ex.extended_leaf_tokens("exl3_ext", 2, rotation={"sides": "in_only"}) == {"custom_rotation"}
    for k in (4.5, 5.5, 6.5):
        name = ex.format_exl3_name(k, allow_extended=True)
        assert ex.parse_exl3_format_name(name, allow_extended=True) == k
        assert ex.trellis_tensor_suffix("exl3_ext") == ".ext.trellis"
        leaf = dict(quant_format="exl3_ext", bits_per_weight=k)
        assert ex.derive_required_must_understand({"k": leaf}) == {"extended_half_rates"}
    ex.validate_must_understand(["pad_tensors"], set(), supported=ex.DAY1_SUPPORTED_TOKENS)
    for declared, supported in (([], tokens), (["period16_mask", "unknown"], ex.RESERVED_MUST_UNDERSTAND_TOKENS),
                                (["period16_mask"], ex.DAY1_SUPPORTED_TOKENS)):
        with pytest.raises(ValueError):
            ex.validate_must_understand(declared, tokens, supported=supported)


def test_projection_cohorts():
    rates = {(0, e, p): 2 for e in range(2) for p in ("gate", "up", "down")}
    ex.validate_moe_projection_cohorts(rates)
    rates.update({(0, e, "down"): 3 for e in range(2)})
    ex.validate_moe_projection_cohorts(rates)
    rates[0, 1, "down"] = 4
    with pytest.raises(ValueError, match="per_expert_mixed_k"):
        ex.validate_moe_projection_cohorts(rates)
    with pytest.raises(ValueError):
        ex.validate_moe_projection_cohorts(rates, allow_per_expert_mixed=True)
    mixed = dict(compat_profile="extended", must_understand=["per_expert_mixed_k"])
    ex.validate_moe_projection_cohorts(rates, **mixed)
    rates.update({(0, e, "gate"): 1 for e in range(2)})
    with pytest.raises(ValueError, match="split_gate_up_k"):
        ex.validate_moe_projection_cohorts(rates, **mixed)
    ex.validate_moe_projection_cohorts(rates, compat_profile="extended",
                                      must_understand=["per_expert_mixed_k", "split_gate_up_k"])
    assert ex.derive_required_must_understand({
        f"layer.{l}.experts.{e}.{p}_proj": dict(quant_format="exl3", bits_per_weight=k)
        for (l, e, p), k in rates.items()}) == {"per_expert_mixed_k", "split_gate_up_k"}


MODEL, PLE = "model.safetensors", "ngram_embedding.safetensors"
MARKER = b"\x2d\xd1\xdc\x83"
WIDTHS = {"I16": 2, "F16": 2, "BF16": 2, "I32": 4, "I64": 8, "U8": 1, "F8_E4M3": 1, "F32": 4}


def add_leaf(case, name, spec, tensors, *, file=MODEL, **meta):
    _, qcfg, shards, markers, arch = case
    shard = shards.setdefault(file, dict(header_len=512, data_size=0, tensors={}))
    stored = {}
    for suffix, (dtype, shape) in tensors.items():
        key = f"{name}.{suffix}"
        size = WIDTHS[dtype] * math.prod(shape)
        start = shard["data_size"]
        shard["data_size"] += size
        shard["tensors"][key] = dict(shape=shape, dtype=dtype, data_offsets=[start, start + size])
        if suffix == "mul1":
            markers[key] = MARKER
        if name != "__exl3_pad__":
            stored[key] = dict(shape=shape.copy(), n_bytes=size, dtype={"I16": "torch.int16"}.get(dtype, dtype))
    if stored:
        arch["expected_leaves"][name] = spec
        qcfg["tensor_storage"][name] = dict(stored_tensors=stored, **meta)


def checkpoint(*tokens, suffix="trellis", words=40, rate=2.5, scales="F16", extras=None, quant_format="exl3", **meta):
    summary = dict(quant_method="exl3", format_version="1.0", codebook="mul1", bits=2.61,
                   compat_profile="extended" if tokens else ex.COMPAT_STRICT, must_understand=list(tokens))
    cfg = dict(quantization_config=copy.deepcopy(summary), tie_word_embeddings=False,
               text_config=dict(tie_word_embeddings=False))
    case = cfg, dict(summary, tensor_storage={}), {}, {}, dict(expected_leaves={}, has_separate_lm_head=True)
    layout = {suffix: ("I16", [8, 16, words]), "suh": (scales, [128]), "svh": (scales, [256]), "mul1": ("I32", [])}
    add_leaf(case, "lm_head", dict(in_f=120, out_f=250), layout | (extras or {}), quant_format=quant_format,
             bits_per_weight=rate, mul1_multiplier=2212286765, **meta)
    return case


def put_index(case):
    shard = case[2][MODEL]
    case[4]["index"] = dict(weight_map=dict.fromkeys(shard["tensors"], MODEL),
                            metadata=dict(total_size=shard["data_size"]))


def malformed(case):
    with pytest.raises(ex.MalformedPqxCheckpointError):
        ex.validate_strict_exllamav3_1_7(*case)


def test_strict_bytes_and_profile_reasons():
    case = checkpoint()
    cfg, qcfg, shards, markers, arch = case
    cfg["quantization_config"]["avg_bits"] = cfg["quantization_config"].pop("bits")
    shards[MODEL]["header_len"] = 100_000_000
    assert ex.validate_strict_exllamav3_1_7(*case) == []
    for scope in (cfg, cfg["text_config"]):
        scope["tie_word_embeddings"] = True
        assert "tie_word_embeddings" in ex.validate_strict_exllamav3_1_7(*case)[0]
        scope["tie_word_embeddings"] = False
    arch["expected_leaves"]["lm_head"]["is_dsv4_attn"] = True
    assert "DSV4" in ex.validate_strict_exllamav3_1_7(*case)[0]
    shards[MODEL]["header_len"] += 1
    malformed(case)


@pytest.mark.parametrize("defect", ["parity", "duplicate", "gap", "tail", "marker", "shape", "dtype", "size",
                                     "missing", "extra", "leaf", "no_scale", "no_marker", "bad_index", "boolean"])
def test_malformed_never_classified_as_extended(defect):
    case = checkpoint()
    cfg, qcfg, shards, markers, arch = case
    shard = shards[MODEL]
    stored = qcfg["tensor_storage"]["lm_head"]["stored_tensors"]
    desc = stored["lm_head.suh"]
    if defect == "parity":
        cfg["quantization_config"]["bits"] = 3
    elif defect == "duplicate":
        shards["second.safetensors"] = copy.deepcopy(shard)
    elif defect == "gap":
        shard["tensors"]["lm_head.suh"]["data_offsets"][0] += 1
    elif defect == "tail":
        shard["data_size"] += 1
    elif defect == "marker":
        markers["lm_head.mul1"] = MARKER[::-1]
    elif defect == "shape":
        desc["shape"] = [16, 8]
    elif defect == "dtype":
        desc["dtype"] = "BF16"
    elif defect == "size":
        desc["n_bytes"] = 255
    elif defect == "missing":
        del shard["tensors"]["lm_head.mul1"]
        shard["data_size"] -= 4
    elif defect == "extra":
        add_leaf(case, "extra", {"shape": [4]}, {"weight": ("F16", [4])})
        del qcfg["tensor_storage"]["extra"], arch["expected_leaves"]["extra"]
    elif defect == "leaf":
        arch["expected_leaves"]["other"] = {}
    elif defect == "no_scale":
        del stored["lm_head.suh"]
    elif defect == "no_marker":
        markers.clear()
    elif defect == "bad_index":
        put_index(case)
        arch["index"]["metadata"]["total_size"] += 1
    elif defect == "boolean":
        shard["tensors"]["lm_head.trellis"]["data_offsets"][0] = False
    malformed(case)


@pytest.mark.parametrize("suffix", ["su", "scale", "mcg", "g_idx", "bias", "ext.trellis"])
def test_extra_suffix_even_when_the_descriptor_matches(suffix):
    malformed(checkpoint(extras={suffix: ("I16", [8])}))


@pytest.mark.parametrize("key,value", [("compat_profile", True), ("compat_profile", "other"), ("format_version", 1.0),
                                       ("format_version", "1.1"), ("bits", True), ("bits", math.nan)])
def test_summary_types(key, value):
    case = checkpoint()
    for cfg in (case[0]["quantization_config"], case[1]):
        cfg[key] = value
    malformed(case)


def test_nested_config_parity_preserves_json_types_and_ignores_key_order():
    case = checkpoint()
    case[0]["quantization_config"]["calibration"] = {"a": [1], "b": False}
    case[1]["calibration"] = {"b": False, "a": [1]}
    assert ex.validate_strict_exllamav3_1_7(*case) == []
    for value in (True, 1.0, math.inf):
        case[1]["calibration"]["a"] = [value]
        malformed(case)


def test_extensions_require_both_declarations_and_physical_suffixes():
    for rate in (True, math.nan, math.inf):
        malformed(checkpoint(rate=rate))
    malformed(checkpoint(suffix="ext.trellis"))
    malformed(checkpoint("period16_mask", period16_mask=0x5555, quant_format="exl3_ext"))
    malformed(checkpoint(suffix="ext.trellis", period16_mask=0x5555, quant_format="exl3_ext"))
    ext = dict(quant_format="exl3_ext", suffix="ext.trellis")
    for case in (checkpoint("period16_mask", period16_mask=0x5555, **ext),
                 checkpoint("extended_half_rates", rate=4.5, words=72, **ext),
                 checkpoint("custom_rotation", "bf16_scales", scales="BF16", **ext,
                            rotation={"scale_dtype": "bf16"})):
        assert ex.validate_strict_exllamav3_1_7(*case)
    case = checkpoint("pad_tensors", "native_fp8_fp4")
    add_leaf(case, "proj", dict(in_f=4, out_f=2), {"weight": ("F8_E4M3", [2, 4]), "weight_scale": ("F32", [2, 1])},
             quant_format="fp8_e4m3", scale_strategy="channel")
    add_leaf(case, "__exl3_pad__", {}, {"000000": ("U8", [256])})
    for cfg in (case[0]["quantization_config"], case[1]):
        cfg["shard_alignment"] = dict(pad_tensors=True)
    put_index(case)
    assert any("F8_E4M3" in reason for reason in ex.validate_strict_exllamav3_1_7(*case))
    case[4]["fused_groups"] = [["lm_head", "proj"]]
    malformed(case)


def test_inherited_rotation_and_legacy_packed_signs():
    case = checkpoint("custom_rotation", "bf16_scales", scales="BF16", suffix="ext.trellis", quant_format="exl3_ext")
    for cfg in (case[0]["quantization_config"], case[1]):
        cfg["rotation_defaults"] = {"exl3": {"scale_dtype": "bf16"}}
    assert "non-default rotation_defaults.exl3" in ex.validate_strict_exllamav3_1_7(*case)
    case = checkpoint()
    add_leaf(case, "q", dict(in_f=256, out_f=128), {
        "trellis": ("I16", [16, 8, 32]), "su": ("I16", [16]), "sv": ("I16", [8]), "mul1": ("I32", [])},
        quant_format="exl3", bits_per_weight=2, mul1_multiplier=2212286765)
    case[4]["fused_groups"] = [["lm_head", "q"]]
    assert ex.validate_strict_exllamav3_1_7(*case) == []
    case[3]["q.mul1"] = MARKER[:-1]
    malformed(case)


def test_moe_tensors_require_both_extension_tokens():
    case = checkpoint("per_expert_mixed_k", "split_gate_up_k")
    for expert, gate in enumerate((2, 3)):
        for proj, k in (("gate", gate), ("up", 2), ("down", 4)):
            suffix = "ext.trellis" if proj == "gate" else "trellis"
            add_leaf(case, f"layers.1.experts.{expert}.{proj}_proj", dict(in_f=128, out_f=128), {
                suffix: ("I16", [8, 8, k * 16]), "suh": ("F16", [128]), "svh": ("F16", [128]), "mul1": ("I32", [])},
                quant_format="exl3", bits_per_weight=k, mul1_multiplier=2212286765)
    assert set(ex.validate_strict_exllamav3_1_7(*case)) == {
        "must_understand: per_expert_mixed_k", "must_understand: split_gate_up_k"}
    for cfg in (case[0]["quantization_config"], case[1]):
        cfg["must_understand"] = ["per_expert_mixed_k"]
    malformed(case)


def test_embedding_and_adjacent_ple_rings_require_an_index_even_for_one_model_shard():
    case = checkpoint()
    add_leaf(case, "embed_tokens", dict(kind="embed_tokens", vocab_size=3, hidden_size=257),
             {"trellis": ("I16", [3, 130]), "signs": ("F16", [2, 256])})
    add_leaf(case, "ple", dict(kind="ple", rows=3, heads=2, layers=1, dim=128), {
        "shard_0.trellis": ("I16", [2, 33]), "shard_1.trellis": ("I16", [1, 33]),
        "head_bias": ("F16", [2, 128]), "head_offsets": ("I64", [2]),
        "head_vocab_sizes": ("I64", [2]), "layer_multipliers": ("I64", [1])}, file=PLE)
    case[2][PLE]["__metadata__"] = dict(format="exl3_ngram_trellis", version="1", codebook="mul1", K="4",
                                       rows="3", row_dim="128", shard_rows="2", source="")
    malformed(case)
    put_index(case)
    assert ex.validate_strict_exllamav3_1_7(*case) == []
    case[4]["expected_leaves"]["embed_tokens"]["hidden_size"] = 256
    malformed(case)
    case[4]["expected_leaves"]["embed_tokens"]["hidden_size"] = 257
    case[2][PLE]["__metadata__"]["version"] = "2"
    malformed(case)


def test_plan_and_menu_dispatch_without_tessera(tmp_path):
    from prismaquant.pact_campaign_plan import campaign_plan_documents
    from prismaquant.pact_campaign_roles import format_lane
    from prismaquant.pact_v2_schedule_builder import _validated_menu

    subprocess.run([sys.executable, "-c", """
import sys
sys.modules["tessera"] = None
from prismaquant.pact_campaign_roles import format_lane
from prismaquant.pact_v2_schedule_builder import _validated_menu
from prismaquant.pact_campaign_plan import campaign_plan_documents
assert format_lane("EXL3_K3P5") == ("EXL3_MUL1", "fp16_unquantized", 896)
assert _validated_menu([("a", "EXL3_K2")], structure="dense", where="test") == {"EXL3_K2": "a"}
try:
    campaign_plan_documents({"lane": "pqx"}, None)
except ValueError as exc:
    assert "PQX Stage 0" in str(exc), exc
else:
    raise AssertionError("accepted physical plan")
"""], check=True)
    assert format_lane("TESSERA_BF16_K1_R1024") == ("TESSERA_BF16_K1", "bf16_unquantized", 1024)
    with pytest.raises(ValueError, match="invalid Tessera format"):
        _validated_menu([("a", "BF16")], structure="dense", where="test")
    with pytest.raises(ValueError, match="invalid PQX"):
        _validated_menu([("a", "EXL3_K01")], structure="dense", where="test")
    assert _validated_menu([("a", "EXL3_K3")], structure="dense", where="test", bind=True) == {"EXL3_K3": "a"}
    (tmp_path / "config.json").write_text('{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]}')
    for lane in ("gguf", "compressed_tensors"):
        with pytest.raises(ValueError, match=f"unsupported PACT campaign lane {lane}"):
            campaign_plan_documents(dict(lane=lane, model=".", tensor_parallel=1), tmp_path)


def test_cli_refuses_tessera_inputs_on_pqx_and_requires_tessera_by_default(monkeypatch, capsys):
    from prismaquant import pact_v2_cli as cli

    monkeypatch.setattr(cli, "find_spec", lambda name: None)
    args = ["--output", "unused", "--pact-objective", "decode_ms", "--pact-wire-cap-bytes", "9",
            "--pact-latency-cap-ms", "1"]
    for flag in cli._FILE_FLAGS.values():
        args.extend([f"--pact-{flag}", "in", f"--pact-{flag}-sha256", "0" * 64])
    for flags, reason in ((["--pact-lane", "pqx"], "PQX refuses"), ([], "PACT solve and replay require Tessera")):
        with pytest.raises(SystemExit) as exc:
            cli.main(args + flags)
        assert exc.value.code == 2 and reason in capsys.readouterr().err


@pytest.mark.parametrize("lane,family", [(None, "TESSERA_BF16_K1"), ("tessera", "TESSERA_BF16_K1"), ("pqx", "EXL3_MUL1")])
def test_raw_embedding_release_rate(lane, family):
    from prismaquant.pact_release_schedule import _release_problem

    plan = dict(embedding={"owner": "lookup"}, fixed_source_bytes={})
    if lane:
        plan["lane"] = lane
    row = dict(time_source="embedding_lookup_v1", assignment={"unit": "BF16"}, resident_bytes=[8], loss=0, wire_bytes=8)
    master, _, _ = _release_problem(dict(budgets=[dict(resident_bytes=8)]),
                                    dict(blocks=[[row]], fixed_wire=0, fixed_resident=[0]), {}, plan,
                                    members={"lookup": ["unit"]}, frames={"BF16/lookup": {"source_sha256": "0" * 64}})
    assert master.blocks["lookup"].menus[0][0].rates == ((family, 4096),)


def test_row_store_ring_prices():
    stores = {"z": dict(rows=3, dim=128, raw_bytes=768), "a": dict(rows=2, dim=256, raw_bytes=528)}
    streamed = ex.price_row_stores(stores, 4)
    assert list(streamed["tables"]) == ["a", "z"]
    assert streamed == dict(total_disk_bytes=458, total_resident_bytes=0, total_raw_bytes=1296, tables={
        "a": dict(rows=2, dim=256, bits=4, streamed=True, row_words=65, row_bytes=130,
                  disk_bytes=260, resident_bytes=0, raw_bytes=528),
        "z": dict(rows=3, dim=128, bits=4, streamed=True, row_words=33, row_bytes=66,
                  disk_bytes=198, resident_bytes=0, raw_bytes=768)})
    del stores["z"]["raw_bytes"]
    resident = ex.price_row_stores(stores, {"z": 2, "a": 4}, streamed=False)
    assert resident["total_raw_bytes"] is None
    assert resident["total_disk_bytes"] == resident["total_resident_bytes"] == 362
    assert resident["tables"]["z"] == dict(rows=3, dim=128, bits=2, streamed=False, row_words=17, row_bytes=34,
                                           disk_bytes=102, resident_bytes=102)


def test_invalid_row_store_prices():
    store = dict(rows=1, dim=32, raw_bytes=0)
    for invalid in (None, [], {}, {1: store}, {"": store}, {"a": []}, {"a": {}}):
        with pytest.raises(ValueError):
            ex.price_row_stores(invalid, 2)
    for field, bad in (("rows", True), ("rows", 0), ("dim", 272), ("dim", 8), ("dim", False),
                       ("raw_bytes", True), ("raw_bytes", -1), ("raw_bytes", None), ("raw_bytes", 1.5)):
        with pytest.raises(ValueError):
            ex.price_row_stores({"a": {**store, field: bad}}, 2)
    for bits in (True, 4., 9, {}, {"b": 4}, {"a": 4, "b": 2}, {"a": True}):
        with pytest.raises(ValueError):
            ex.price_row_stores({"a": store}, bits)
    with pytest.raises(ValueError):
        ex.price_row_stores({"a": store}, 4, streamed=1)
