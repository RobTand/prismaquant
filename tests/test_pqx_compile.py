"""Native pqx-1.0 emission, fail-closed validation and the provenance scan (T-WIRE-1..3, R1 P0-01, P1-11/12/14).

These tests need no serving stack. ``test_pqx_vllm_pqx_contract.py`` loads the same releases through the pinned
vllm-pqx reader and round-trips the frozen Zstd sidecar."""
import copy
import json
from dataclasses import asdict, replace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.urtq_spec import URTQ1_MARKER, URTQ1_QUARTER_RATES_TOKEN, leaf_descriptor, urtq_rate, validate_pqx_1_0, validate_pqx_1_1
from prismaquant.pqx_cache import PqxCache
from prismaquant.pqx_compile import (plane_sha256, compile_pqx_checkpoint, compile_pqx_release, pqx_leaf,
                                      read_checkpoint_headers, scan_provenance)
from prismaquant.pqx_pool import CacheKey
from prismaquant.pqx_spec import MUL1_MULTIPLIER, read_pqx_sidecar, validate_strict_exllamav3_1_7

from tests.pqx_release_fixtures import CONFIG, GEN, K, PRIVATE, Q, V, urtq, pinned_leaf, release, rtq1


def test_pure_urtq1_release_matches_the_wire_contract(tmp_path):
    """T-WIRE-1: summary, physical headers, marker bytes, the derived token union and an explicit plain owner."""
    out, cfg, sidecar, shards, markers, starts = release(tmp_path, {Q: urtq(4.5), K: urtq(2)})
    summary = cfg["quantization_config"]
    assert {k: summary[k] for k in ("quant_method", "format_version", "compat_profile", "codebook", "must_understand")} == dict(
        quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", codebook="urtq1_cubic",
        must_understand=["custom_rotation", "urtq1"])
    assert summary["bits"] == 8 * (2 * 1 * 72 * 2 + 96 + 2 * 1 * 32 * 2 + 96) / (2 * 512)
    assert sidecar["leaf_defaults"]["quant_format"] == "urtq1" and sidecar["leaf_overrides"]["model.norm"] == {
        "quant_format": "bf16"}
    assert "_name_or_path" not in cfg and (out / "quantization_config.json.gz").exists()
    tensors = shards["model.safetensors"]["tensors"]
    assert (tensors[f"{Q}.ext.trellis"]["dtype"], tensors[f"{Q}.ext.trellis"]["shape"]) == ("I16", [2, 1, 72])
    assert not {f"{Q}.mul1", f"{Q}.trellis", f"{Q}.suh", f"{Q}.svh"} & tensors.keys()
    raw = (out / "model.safetensors").read_bytes()
    begin = starts["model.safetensors"] + tensors[f"{Q}.urtq1"]["data_offsets"][0]
    assert URTQ1_MARKER == 0x31515455 and raw[begin:begin + 4] == URTQ1_MARKER.to_bytes(4, "little") == markers[f"{Q}.urtq1"]
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == ["custom_rotation", "urtq1"]


def test_compile_pqx_release_emits_quarter_rates_token_only_when_effective(tmp_path):
    """#6621/#6627: allow_v11 emits pqx-1.1 iff an effective quarter-rate leaf exists; stray caller token fails closed."""
    (tmp_path / "v10_bad").mkdir()
    (tmp_path / "v10").mkdir()
    (tmp_path / "v11").mkdir()
    with pytest.raises(ValueError, match="unsupported must_understand"):
        release(tmp_path / "v10_bad", {Q: urtq(4), K: urtq(1.5)}, tokens=[URTQ1_QUARTER_RATES_TOKEN], allow_v11=True)
    out_v10, cfg_v10, sidecar_v10, shards_v10, markers_v10, _ = release(
        tmp_path / "v10", {Q: urtq(4), K: urtq(1.5)}, allow_v11=True
    )
    summary_v10 = cfg_v10["quantization_config"]
    assert summary_v10["compat_profile"] == "pqx-1.0" and summary_v10["format_version"] == "1.0"
    assert URTQ1_QUARTER_RATES_TOKEN not in summary_v10["must_understand"]
    assert validate_pqx_1_0(cfg_v10, sidecar_v10, shards_v10, markers_v10) == summary_v10["must_understand"]

    k_in, n_out = 32, 16
    words = urtq_rate(0.75, allow_v11=True).words
    q_tensors = {
        "ext.trellis": torch.randint(-2 ** 15, 2 ** 15, (k_in // 16, n_out // 16, words), generator=GEN, dtype=torch.int16),
        "urtq1": torch.tensor(URTQ1_MARKER, dtype=torch.int32),
        "su": (torch.rand(k_in, generator=GEN) + 0.5).to(torch.float16),
        "sv": (torch.rand(n_out, generator=GEN) + 0.5).to(torch.float16),
    }
    q_leaf = pinned_leaf(leaf_descriptor(0.75, "fp16", allow_v11=True), q_tensors, k_in * n_out)
    out_v11, cfg_v11, sidecar_v11, shards_v11, markers_v11, _ = release(
        tmp_path / "v11", {Q: urtq(4), K: q_leaf}, allow_v11=True
    )
    summary_v11 = cfg_v11["quantization_config"]
    assert summary_v11["compat_profile"] == "pqx-1.1" and summary_v11["format_version"] == "1.1"
    assert URTQ1_QUARTER_RATES_TOKEN in summary_v11["must_understand"]
    assert validate_pqx_1_1(cfg_v11, sidecar_v11, shards_v11, markers_v11) == summary_v11["must_understand"]


def test_hybrid_bf16_scale_and_bf16_leaf_releases_derive_their_tokens(tmp_path):
    bf16_leaf = pinned_leaf(dict(quant_format="bf16"), {"weight": torch.ones(16, 32, dtype=torch.bfloat16)}, 512)
    leaves = {Q: urtq(4.5, dtype=torch.bfloat16), V: rtq1(), K: bf16_leaf}
    _, cfg, sidecar, shards, markers, _ = release(tmp_path, leaves)
    summary = cfg["quantization_config"]
    assert summary["codebook"] == "mul1" and sidecar["leaf_overrides"][V]["mul1_multiplier"] == MUL1_MULTIPLIER
    assert summary["must_understand"] == sorted({"urtq1", "custom_rotation", "bf16_scales", "rtq1", "extended_half_rates"})
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == summary["must_understand"]


def test_passthrough_cannot_replace_a_selected_plane(tmp_path):
    """P0-01: a same-shaped passthrough ``.sv`` or ``.ext.trellis`` with other bytes is refused; nothing publishes."""
    leaf = urtq(4)
    for name, tensor in ((f"{Q}.sv", leaf.tensors["sv"] + 1), (f"{Q}.ext.trellis", leaf.tensors["ext.trellis"] ^ 1),
                         (f"{Q}.bias", torch.zeros(16, dtype=torch.float16))):
        with pytest.raises(ValueError, match="duplicate physical tensor"):
            compile_pqx_release(tmp_path / "out", {Q: leaf}, config=CONFIG, private=PRIVATE, passthrough={name: tensor},
                                sidecar_compression="gzip")
        assert not (tmp_path / "out").exists() and not [p for p in tmp_path.iterdir() if p.name.startswith(".out")]


def test_a_plane_that_differs_from_its_pin_is_refused(tmp_path):
    leaf = urtq(4)
    swapped = replace(leaf, tensors=dict(leaf.tensors, sv=leaf.tensors["sv"] * 2))
    with pytest.raises(ValueError, match="differs from its selected pin"):
        compile_pqx_release(tmp_path / "out", {Q: swapped}, config=CONFIG, private=PRIVATE, sidecar_compression="gzip")
    assert not (tmp_path / "out").exists()


def test_legacy_readers_relabels_and_extra_planes_fail_closed(tmp_path):
    """T-WIRE-2 and P1-12: strict reader, relabel, marker, extra plane, unknown descriptor field and token checks."""
    _, cfg, sidecar, shards, markers, _ = release(tmp_path, {Q: urtq(4), V: rtq1()})
    with pytest.raises(ValueError, match="format or profile"):  # quant_method pqx, compat_profile pqx-1.0
        validate_strict_exllamav3_1_7(cfg, sidecar, shards, markers, dict(expected_leaves={}))
    relabeled = copy.deepcopy(sidecar)
    relabeled.setdefault("leaf_overrides", {})[Q] = dict(rtq1().descriptor)
    with pytest.raises(ValueError, match="legacy tensor set"):
        validate_pqx_1_0(cfg, relabeled, shards, markers)
    with pytest.raises(ValueError, match="marker"):
        validate_pqx_1_0(cfg, sidecar, shards, markers | {f"{Q}.urtq1": MUL1_MULTIPLIER.to_bytes(4, "little")})
    for extra_key, header in ((f"{V}.su", dict(dtype="F16", shape=[128])), (f"{Q}.svh", dict(dtype="F16", shape=[16])),
                              ("model.norm.scale", dict(dtype="F32", shape=[32]))):
        extra = copy.deepcopy(shards)
        extra["model.safetensors"]["tensors"][extra_key] = dict(header, data_offsets=[0, 2])
        with pytest.raises(ValueError):
            validate_pqx_1_0(cfg, sidecar, extra, markers)
    noisy = copy.deepcopy(sidecar)
    noisy["leaf_overrides"]["model.norm"] = dict(quant_format="bf16", note="x")
    with pytest.raises(ValueError, match="descriptor"):
        validate_pqx_1_0(cfg, noisy, shards, markers)
    for change in (dict(codebook="urtq1_cubic"), dict(must_understand=["rtq1", "extended_half_rates"]),
                   dict(must_understand=sorted(cfg["quantization_config"]["must_understand"] + ["made_up"]))):
        bad = copy.deepcopy(cfg)
        bad["quantization_config"].update(change)
        with pytest.raises(ValueError):
            validate_pqx_1_0(bad, {**sidecar, **change}, shards, markers)


def test_mixed_rate_legacy_cohort_requires_the_extended_suffix(tmp_path):
    def mul1(rate, suffix):
        key = CacheKey("e", rate, "mul1", "s", "c", "v1", 0.0, 0, "refit", "ieee_fp32")
        tensors = {suffix: torch.zeros(8, 8, 16 * rate, dtype=torch.int16), "suh": torch.ones(128, dtype=torch.float16),
                   "svh": torch.ones(128, dtype=torch.float16), "mul1": torch.tensor(MUL1_MULTIPLIER - 2 ** 32,
                                                                                    dtype=torch.int32)}
        return pqx_leaf(key, tensors, {s: plane_sha256(t) for s, t in tensors.items()}, 128 * 128)

    experts = "model.layers.0.mlp.experts"
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    good = {f"{experts}.0.down_proj": mul1(3, "ext.trellis"), f"{experts}.1.down_proj": mul1(4, "ext.trellis")}
    _, cfg, sidecar, shards, markers, _ = release(tmp_path / "a", good)
    assert "per_expert_mixed_k" in cfg["quantization_config"]["must_understand"]
    with pytest.raises(ValueError, match="mixed-rate cohort requires .ext.trellis"):
        release(tmp_path / "b", {f"{experts}.0.down_proj": mul1(3, "trellis"), f"{experts}.1.down_proj": mul1(4, "trellis")})


SURFACES = {
    "wire verdicts": dict(config=CONFIG | {"wire_health_escapes": {"x": {"q": "damaged"}}}),
    "config value": dict(config=CONFIG | {"note": "trained on worker-node-3"}),
    "config key": dict(config=CONFIG | {"theta_sha256": "0" * 64}),
    "config digest value": dict(config=CONFIG | {"lineage": "7e" * 32}),
    "tensor name": dict(passthrough={"enc-0.9.7.weight": torch.ones(4, dtype=torch.bfloat16)}),
    "ipv4": dict(config=CONFIG | {"mirror": "10.0.0.7"}),
    "path": dict(config=CONFIG | {"cache": "/data/cal/wikitext-fit"}),
}


@pytest.mark.parametrize("surface", list(SURFACES))
def test_provenance_scan_refuses_private_identifiers_on_every_surface(tmp_path, surface):
    """T-WIRE-3 and P1-14: injected private values on each metadata surface; refusal publishes nothing."""
    kwargs = dict(config=CONFIG, passthrough={}) | SURFACES[surface]
    with pytest.raises(ValueError, match="provenance"):
        compile_pqx_release(tmp_path / "out", {Q: urtq(4)}, private=PRIVATE, sidecar_compression="gzip", **kwargs)
    assert not (tmp_path / "out").exists()


def test_descriptor_fields_outside_the_allowlist_never_reach_the_sidecar(tmp_path):
    leaf = urtq(4)
    with pytest.raises(ValueError, match="allowlist"):
        compile_pqx_release(tmp_path / "out", {Q: replace(leaf, descriptor=dict(leaf.descriptor, encoder="enc"))},
                            config=CONFIG, private=PRIVATE, sidecar_compression="gzip")
    with pytest.raises(ValueError, match="private identifiers"):
        compile_pqx_release(tmp_path / "out", {Q: leaf}, config=CONFIG, private={}, sidecar_compression="gzip")


def test_clean_release_passes_the_scan_and_refuses_an_existing_directory(tmp_path):
    out, *_ = release(tmp_path, {Q: urtq(4)})
    scan_provenance(out, PRIVATE)
    with pytest.raises(FileExistsError):
        compile_pqx_release(out, {Q: urtq(4)}, config=CONFIG, private=PRIVATE, sidecar_compression="gzip")


def test_sharded_release_writes_an_index_and_validates(tmp_path):
    leaves = {f"model.layers.{i}.mlp.down_proj": urtq(4, k=256, n=256) for i in range(3)}
    out, cfg, sidecar, shards, markers, _ = release(tmp_path, leaves, shard_size_mb=0)
    assert len(shards) >= 3 and (out / "model.safetensors.index.json").exists()
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {k for s in shards.values() for k in s["tensors"]}
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == ["custom_rotation", "urtq1"]


def test_source_checkpoint_compiles_a_pool_allocation_with_pinned_planes(tmp_path):
    """P1-11: the source-to-release path reads the winning pool entry, pins it, passes plain tensors and copies
    assets. A BF16 leaf counts in the quantizable population."""
    src = tmp_path / "src"
    src.mkdir()
    weights = {Q + ".weight": torch.randn(16, 32, generator=GEN).bfloat16(), K + ".weight": torch.randn(16, 32).bfloat16(),
               "model.norm.weight": torch.ones(32, dtype=torch.bfloat16)}
    save_file(weights, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(CONFIG))
    (src / "tokenizer.json").write_text("{}")
    leaf = urtq(4)
    key = CacheKey(Q, 4, "urtq1_cubic", "src", "cal", "enc", 0.025, 19021, "refit_p2", "ieee_fp32",
                   quant_format="urtq1", scale_fit="kl_kfac_full")
    pool = tmp_path / "pool"
    cache = PqxCache(pool)
    cache.put_tensors(key, leaf.tensors)
    allocation = {Q: dict(format="URTQ1_KA4_M0000", cache_key=asdict(key), size=cache.get(key)["size"],
                          sha256=cache.entry_digests(key)[0]),
                  K: dict(format="BF16")}
    result = compile_pqx_checkpoint(src, pool, allocation, tmp_path / "out", private=PRIVATE, sidecar_compression="gzip")
    out = tmp_path / "out"
    shards, markers, starts, _ = read_checkpoint_headers(out)
    tensors = shards["model.safetensors"]["tensors"]
    raw = (out / "model.safetensors").read_bytes()
    for suffix in ("ext.trellis", "su", "sv"):
        begin, end = tensors[f"{Q}.{suffix}"]["data_offsets"]
        assert raw[starts["model.safetensors"] + begin:starts["model.safetensors"] + end] == leaf.tensors[suffix].numpy().tobytes()
    assert (out / "tokenizer.json").exists() and result["summary"]["bits"] == 8 * (2 * 64 * 2 + 96 + 16 * 32 * 2) / (2 * 512)
    cfg, sidecar = json.loads((out / "config.json").read_text()), read_pqx_sidecar(out)
    assert sidecar.get("leaf_overrides", {}).get(K, sidecar["leaf_defaults"]) == {"quant_format": "bf16"}
    assert validate_pqx_1_0(cfg, sidecar, shards, markers)
    native_res = compile_pqx_checkpoint(src, pool, {K: dict(format="FP8_E4M3")}, tmp_path / "native", private=PRIVATE,
                                        sidecar_compression="gzip")
    assert "native_fp8_fp4" in native_res["summary"]["must_understand"]
    with pytest.raises(ValueError, match="needs a pool entry or supported native format"):
        compile_pqx_checkpoint(src, pool, {K: dict(format="UNKNOWN_FMT")}, tmp_path / "bad_native", private=PRIVATE,
                               sidecar_compression="gzip")


def test_malformed_native_leaf_is_refused_before_publication(tmp_path):
    bad = pinned_leaf(dict(quant_format="fp8_e4m3", scale_strategy="channel"),
                  {"weight": torch.zeros(16, 32).to(torch.float8_e4m3fn)}, 512)
    with pytest.raises(ValueError, match="native planes"):
        release(tmp_path, {Q: urtq(4), K: bad})
    assert not (tmp_path / "release").exists()


def test_strict_legacy_reader_refuses_a_pqx_release(tmp_path):
    """T-WIRE-2: the strict mul1 reader refuses a pqx-1.0 release. tests/test_pqx_spec.py holds its legacy controls."""
    _, cfg, sidecar, shards, markers, _ = release(tmp_path, {Q: urtq(4)})
    with pytest.raises(ValueError, match="format or profile"):
        validate_strict_exllamav3_1_7(cfg, sidecar, shards, markers, dict(expected_leaves={}))


def test_the_compiler_reads_only_the_selected_owner_format_and_pinned_file(tmp_path):
    """R2 #1: an allocation may not hand one leaf another owner's entry, another rate, or an unpinned file."""
    src = tmp_path / "src"
    src.mkdir()
    save_file({Q + ".weight": torch.randn(16, 32, generator=GEN).bfloat16(),
               K + ".weight": torch.randn(16, 32, generator=GEN).bfloat16()}, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(CONFIG))
    pool = tmp_path / "pool"
    cache = PqxCache(pool)
    key = CacheKey(Q, 4, "urtq1_cubic", "src", "cal", "enc", 0.025, 19021, "refit_p2", "ieee_fp32", quant_format="urtq1")
    cache.put_tensors(key, urtq(4).tensors)
    pinned = dict(format="URTQ1_KA4_M0000", cache_key=asdict(key), size=cache.get(key)["size"],
                  sha256=cache.entry_digests(key)[0])
    cases = {"swapped owner": {Q: dict(format="BF16"), K: pinned},  # K gets Q's entry with Q's valid pins.
             "wrong rate": {Q: dict(pinned, format="URTQ1_KA6_M0000")},
             "unpinned": {Q: {k: v for k, v in pinned.items() if k != "sha256"}}}
    for i, allocation in enumerate(cases.values()):
        with pytest.raises(ValueError, match="not the selected"):
            compile_pqx_checkpoint(src, pool, allocation, tmp_path / f"bad{i}", private=PRIVATE,
                                   sidecar_compression="gzip")
        assert not (tmp_path / f"bad{i}").exists()
    compile_pqx_checkpoint(src, pool, {Q: pinned}, tmp_path / "out", private=PRIVATE, sidecar_compression="gzip")


def test_urtq1_descriptor_type_and_duplicate_token_strictness_blocks_publication(tmp_path):
    """R1 P0-1 & P1 #4: match vllm-pqx strict type/presence rules for block_size, logical_shape, tile_words, compute_hint, must_understand."""
    base = urtq(2)
    bad_descriptors = {
        "bool_block_size": dict(base.descriptor, rotation=dict(base.descriptor["rotation"], block_size=False)),
        "float_block_size": dict(base.descriptor, rotation=dict(base.descriptor["rotation"], block_size=0.0)),
        "null_logical_shape": dict(base.descriptor, logical_shape=None),
        "bool_logical_shape": dict(base.descriptor, logical_shape=[True, 16]),
        "float_tile_words": dict(base.descriptor, tile_words=32.0),
        "bool_tile_words": dict(base.descriptor, tile_words=True),
        "null_tile_words": dict(base.descriptor, tile_words=None),
        "null_compute_hint": dict(base.descriptor, compute_hint=None),
        "list_compute_hint": dict(base.descriptor, compute_hint=[]),
        "str_compute_hint": dict(base.descriptor, compute_hint="fp16"),
    }
    for name, desc in bad_descriptors.items():
        out = tmp_path / f"pub_{name}"
        bad_leaf = replace(base, descriptor=desc)
        with pytest.raises(ValueError, match="invalid URTQ1"):
            compile_pqx_release(out, {Q: bad_leaf}, config=CONFIG, private=PRIVATE, sidecar_compression="gzip")
        assert not out.exists() and not [p for p in tmp_path.iterdir() if p.name.startswith(f".pub_{name}")]

    # Valid dict compute_hint publishes cleanly.
    ok_dir = tmp_path / "ok_hint"
    ok_dir.mkdir()
    _, ok_cfg, ok_sidecar, ok_shards, ok_markers, _ = release(
        ok_dir, {Q: replace(base, descriptor=dict(base.descriptor, compute_hint={"prefill_activation": "int8"}))}
    )
    assert validate_pqx_1_0(ok_cfg, ok_sidecar, ok_shards, ok_markers) == ["custom_rotation", "urtq1"]

    # Non-dict top-level compute_hint in sidecar/summary fails closed.
    bad_top_cfg = copy.deepcopy(ok_cfg)
    bad_top_cfg["quantization_config"]["compute_hint"] = None
    bad_top_sidecar = {**ok_sidecar, "compute_hint": None}
    with pytest.raises(ValueError, match="compute_hint"):
        validate_pqx_1_0(bad_top_cfg, bad_top_sidecar, ok_shards, ok_markers)

    # Duplicate must_understand tokens must fail closed in validate_pqx_1_0.
    good = tmp_path / "good"
    good.mkdir()
    _, cfg, sidecar, shards, markers, _ = release(good, {Q: base})
    dup_tokens = ["urtq1", "custom_rotation", "urtq1"]
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["quantization_config"]["must_understand"] = dup_tokens
    bad_sidecar = {**sidecar, "must_understand": dup_tokens}
    with pytest.raises(ValueError, match="duplicate must_understand"):
        validate_pqx_1_0(bad_cfg, bad_sidecar, shards, markers)


def test_expert_leaf_name_grammar_matches_reader_for_bare_projections_and_root_experts(tmp_path):
    """P1 #3: refuse bare gate/up/down expert leaf names and derive mixed-rate tokens on root-level experts.<n>.<proj>."""
    bf16_leaf = pinned_leaf(dict(quant_format="bf16"), {"weight": torch.ones(16, 32, dtype=torch.bfloat16)}, 512)
    for bad_name, leaf in (
        ("model.layers.0.mlp.experts.0.gate", urtq(4)),
        ("model.layers.0.mlp.experts.0.up", urtq(4)),
        ("model.layers.0.mlp.experts.0.down", bf16_leaf),
        ("experts.0.gate", urtq(4)),
    ):
        out = tmp_path / bad_name.replace(".", "_")
        with pytest.raises(ValueError, match="unrecognized MoE projection"):
            compile_pqx_release(out, {bad_name: leaf}, config=CONFIG, private=PRIVATE, sidecar_compression="gzip")
        assert not out.exists()

    # Root-level experts.0.gate_proj + experts.1.gate_proj with mixed rates must derive per_expert_mixed_k.
    mixed_dir = tmp_path / "root_mixed"
    mixed_dir.mkdir()
    _, cfg, sidecar, shards, markers, _ = release(
        mixed_dir,
        {
            "experts.0.gate_proj": urtq(4),
            "experts.0.up_proj": urtq(4),
            "experts.1.gate_proj": urtq(3),
            "experts.1.up_proj": urtq(3),
        },
    )
    assert "per_expert_mixed_k" in cfg["quantization_config"]["must_understand"]
    assert "split_gate_up_k" not in cfg["quantization_config"]["must_understand"]
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == cfg["quantization_config"]["must_understand"]

    # Stripping per_expert_mixed_k from the root-level expert release must fail closed.
    stripped = [t for t in cfg["quantization_config"]["must_understand"] if t != "per_expert_mixed_k"]
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["quantization_config"]["must_understand"] = stripped
    with pytest.raises(ValueError, match="must_understand lacks"):
        validate_pqx_1_0(bad_cfg, {**sidecar, "must_understand": stripped}, shards, markers)

    # Root-level split gate/up rate must derive split_gate_up_k.
    split_dir = tmp_path / "root_split"
    split_dir.mkdir()
    _, scfg, ssidecar, sshards, smarkers, _ = release(
        split_dir,
        {"experts.0.gate_proj": urtq(4), "experts.0.up_proj": urtq(3)},
    )
    assert "split_gate_up_k" in scfg["quantization_config"]["must_understand"]
    assert validate_pqx_1_0(scfg, ssidecar, sshards, smarkers) == scfg["quantization_config"]["must_understand"]

    # Duplicate canonical MoE projection aliases on the same expert (e.g. down_proj + w2) must fail closed.
    for tag, dup_leaves in (
        ("dup_mixed", {"experts.0.down_proj": urtq(4), "experts.0.w2": urtq(3)}),
        ("dup_same", {"experts.0.down_proj": urtq(4), "experts.0.w2": urtq(4)}),
        ("dup_plain", {"experts.0.down_proj": bf16_leaf, "experts.0.w2": urtq(4)}),
    ):
        dup_out = tmp_path / tag
        with pytest.raises(ValueError, match="duplicate MoE projection"):
            compile_pqx_release(dup_out, dup_leaves, config=CONFIG, private=PRIVATE, sidecar_compression="gzip")
        assert not dup_out.exists()


def test_checkpoint_pins_plain_offsets_and_copied_bytes(tmp_path, monkeypatch):
    from prismaquant import pqx_compile as compiler

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    path = src / "model.safetensors"
    a, b = "model.a.weight", "model.b.weight"
    save_file({a: torch.ones(16), b: torch.full((16,), 2.), Q + ".weight": torch.ones(16, 32)}, path)
    (src / "config.json").write_text(json.dumps(CONFIG))
    raw = path.read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")
    alternate = raw[:start].replace(a.encode(), b"model.x.weight").replace(b.encode(), a.encode()).replace(b"model.x.weight", b.encode())
    assert alternate != raw[:start]
    path.write_bytes(alternate + raw[start:])

    def restore(directory):
        headers = read_checkpoint_headers(directory)
        if directory == src:
            path.write_bytes(raw)
        return headers

    monkeypatch.setattr(compiler, "read_checkpoint_headers", restore)
    args = src, tmp_path / "pool", {Q: dict(format="BF16")}, out
    with pytest.raises(ValueError, match="shard header changed since planning"):
        compile_pqx_checkpoint(*args, private=PRIVATE)
    assert not out.exists()
    write = compiler._write_planes

    def corrupt(destination, planes, pins):
        data = bytearray(raw)
        data[planes[a].begin] ^= 1
        path.write_bytes(data)
        return write(destination, planes, pins)

    monkeypatch.setattr(compiler, "_write_planes", corrupt)
    with pytest.raises(ValueError, match="written span differs from its selected pin"):
        compile_pqx_checkpoint(*args, private=PRIVATE)
    assert not out.exists()
