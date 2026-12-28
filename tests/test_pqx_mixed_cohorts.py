"""CPU only. Budget two cores and 2 GiB per worker, including the import check child."""
import json
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType

import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant import pqx_compile as compiler, pqx_qad as qad, pqx_spec as ex
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pqx_cache import CacheKey, PqxCache
from prismaquant.pact_campaign_io import write
from prismaquant.pact_campaign_prices import assemble_pqx_prices
from prismaquant.pact_v2_binder import (
    CoverageError, WorkloadCaps, bind_pqx_problem, pqx_cohorts, validate_pqx_assignment,
)

STACK = "model.layers.0.feed_forward.experts"
MIXED, SPLIT = "per_expert_mixed_k", "split_gate_up_k"
K2, HALF, K3 = "EXL3_K2", "EXL3_K2P5", "EXL3_K3"
CAPS = WorkloadCaps(None, None, None, None)


def test_exact_k2_rates():
    assert ex.STRICT_K2_RATES == (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
    assert ex.EXTENDED_K2_RATES == (9, 11, 13)
    for k2 in ex.STRICT_K2_RATES + ex.EXTENDED_K2_RATES:
        extended = k2 in (9, 11, 13)
        rate = ex.k2_to_rate(k2, allow_extended=extended)
        assert rate == k2 / 2 and type(rate) is (float if k2 % 2 else int)
        assert ex.rate_to_k2(rate, allow_extended=extended) == k2
    for bad in (True, 1, 17, 4.0, 9, 15):
        with pytest.raises(ValueError):
            ex.k2_to_rate(bad)
    for bad in (False, 4.0, 4.5):
        with pytest.raises(ValueError):
            ex.rate_to_k2(bad)


@pytest.mark.parametrize("short,long,role", [("w1", "gate_proj", "gate"), ("w2", "down_proj", "down"),
                                             ("w3", "up_proj", "up")])
def test_role_names_and_declarations(short, long, role):
    mlp = "model.layers.0.mlp.experts"
    assert ex.resolve_moe_expert_role(f"{mlp}.1.{long}") == (mlp, 1, role)
    assert ex.resolve_moe_expert_role(f"{STACK}.1.{short}") == (STACK, 1, role)
    assert ex.resolve_moe_expert_role(f"experts.1.{long}") == ("experts", 1, role)
    assert ex.resolve_moe_expert_role(f"experts.1.{short}") == ("experts", 1, role)
    spec = MappingProxyType(dict(structure="routed_moe", layer=STACK, expert="1", projection=long))
    assert ex.resolve_moe_expert_role("custom", spec) == (STACK, 1, role)
    assert ex.resolve_moe_expert_role("custom", dict(spec, moe_role=["other", 0, short])) == ("other", 0, role)
    assert ex.resolve_moe_expert_role("custom", dict(spec, moe_role=["other", 0, role])) == ("other", 0, role)
    assert ex.resolve_moe_expert_role("model.layers.0.mlp.shared_expert.gate_proj", {"structure": "dense"}) is None


def test_invalid_roles_and_alias_collisions():
    for name in ("fc1", "w1_proj", "sub.w1", "gate", "up", "down"):
        for prefix in (STACK, "experts"):
            leaf = f"{prefix}.0.{name}"
            with pytest.raises(ValueError, match="unrecognized MoE projection"):
                ex.resolve_moe_expert_role(leaf)
            with pytest.raises(ValueError, match="cannot be dense"):
                ex.resolve_moe_expert_role(leaf, {"structure": "dense"})
    with pytest.raises(ValueError, match="cannot be dense"):
        ex.resolve_moe_expert_role("experts.0.gate_proj", {"structure": "dense"})
    with pytest.raises(ValueError, match="missing moe_role"):
        ex.resolve_moe_expert_role("custom", {"structure": "routed_moe"})
    with pytest.raises(ValueError, match="expert id"):
        ex.resolve_moe_expert_role(f"{STACK}.01.w1")
    for role in (["", 1, "w1"], [STACK, True, "w1"], [STACK, -1, "w2"], ["missing"], [STACK, 1, []]):
        with pytest.raises(ValueError):
            ex.resolve_moe_expert_role("custom", dict(moe_role=role))
    with pytest.raises(ValueError, match="duplicate MoE projection"):
        ex.validate_moe_projection_cohorts({(0, "0", "w1"): 2, (0, 0, "gate_proj"): 2})
    with pytest.raises(ValueError, match="duplicate MoE projection"):
        ex.derive_required_must_understand({f"{STACK}.0.{p}": dict(quant_format="exl3", bits_per_weight=2)
                                            for p in ("gate_proj", "w1")})


def test_declared_roles_control_suffixes_for_custom_names():
    storage = {n: dict(quant_format="exl3", bits_per_weight=k, stored_tensors={n + ".ext.trellis": {}})
               for n, k in (("first", 2), ("second", 3))}
    expected = {"first": dict(moe_role=[STACK, 0, "w2"]),
                "second": dict(structure="routed_moe", layer=STACK, expert=1, projection="down_proj")}
    assert ex.derive_required_must_understand(storage, expected_leaves=expected) == {MIXED}
    with pytest.raises(ValueError, match="first.trellis"):
        ex.derive_required_must_understand(storage)


def test_split_gate_up_k_requires_both_gate_and_up_trellis_rates():
    """Astra P2 #1: single-projection gate-only or up-only trellis experts do not emit split_gate_up_k."""
    for single in ({(STACK, 0, "gate"): 4}, {(STACK, 0, "up"): 3}, {(STACK, 0, "down"): 4}):
        tokens, _, _ = ex.moe_cohort_tokens(single, True)
        assert SPLIT not in tokens
    assert SPLIT not in ex.moe_cohort_tokens({(STACK, 0, "gate"): 4, (STACK, 0, "up"): 4}, True)[0]
    assert SPLIT in ex.moe_cohort_tokens({(STACK, 0, "gate"): 4, (STACK, 0, "up"): 3}, True)[0]
    # Mixed BF16 up_proj + trellis gate_proj leaves only one trellis projection -> no split_gate_up_k.
    storage = {
        f"{STACK}.0.gate_proj": dict(quant_format="exl3", bits_per_weight=4),
        f"{STACK}.0.up_proj": dict(quant_format="bf16"),
    }
    assert SPLIT not in ex.derive_required_must_understand(storage)


def test_masks_and_required_tokens():
    derive = ex.derive_required_must_understand
    meta = dict(quant_format="exl3", bits_per_weight=4)
    assert ex.canonical_period16_mask(4) == 0 and ex.canonical_period16_mask(2.5) == 0xAAAA
    assert ex.trellis_tensor_suffix("exl3") == ".trellis"
    assert ex.trellis_tensor_suffix("exl3", mixed_cohort=True) == ".ext.trellis"
    assert derive({"p": meta}) == derive({"p": dict(meta, period16_mask=0)}) == frozenset()
    for rate in (True, 4.0, float("nan"), float("inf"), 0, 9):
        with pytest.raises(ValueError):
            ex.canonical_period16_mask(rate)
    for rate, mask in ((4, 0xAAAA), (8, 1), (4.0, 0), (2, False), (3, 0xFFFF)):
        with pytest.raises(ValueError):
            ex.resolve_extended_rate(rate, mask)
    for changes in (dict(ka=8, period16_mask=1), dict(ka=3), dict(quant_format="unknown"),
                    dict(stored_tensors={"p.trellis": {}, "p.trellis_ext": {}})):
        with pytest.raises(ValueError):
            derive({"p": meta | changes})
    meta["quant_format"] = "exl3_ext"
    assert derive({"p": dict(meta, bits_per_weight=4.5)}) == {"extended_half_rates"}
    assert derive({"p": dict(meta, bits_per_weight=2.5, period16_mask=0x5555)}) == {"period16_mask"}
    native = dict(quant_format="fp8_e4m3", rotation=dict(kind="hadamard", block_size=128, sides="in_out", scale_dtype="bf16"))
    assert derive({"p": native}) == {"native_fp8_fp4", "custom_rotation", "bf16_scales"}


def test_capabilities_require_explicit_tokens():
    resolve = ex.resolve_cohort_capabilities
    assert resolve(ex.COMPAT_STRICT) == (False, False)
    assert resolve("extended", [SPLIT]) == (False, True)
    assert ex.EXTENDED_MOE_SUPPORTED_TOKENS == {"pad_tensors", MIXED}
    for kwargs in (dict(must_understand=["pad_tensors"]), dict(must_understand=[MIXED]),
                   dict(allow_per_expert_mixed=True), dict(allow_split_gate_up=True)):
        with pytest.raises(ValueError):
            resolve(ex.COMPAT_STRICT, **kwargs)
    for profile, tokens in ((None, []), ("other", []), ("extended", MIXED), ("extended", [True]),
                            ("extended", None), ("extended", ["unknown"])):
        with pytest.raises(ValueError):
            resolve(profile, tokens)
    for kwargs in (dict(allow_per_expert_mixed=False), dict(allow_split_gate_up=True), dict(allow_per_expert_mixed=1)):
        with pytest.raises(ValueError):
            resolve("extended", [MIXED], **kwargs)
    for rate in (4.5, 5.5, 6.5):
        rates = {(0, 0, "w2"): rate}
        for profile in (ex.COMPAT_STRICT, "extended"):
            with pytest.raises(ValueError, match="rate"):
                ex.validate_moe_projection_cohorts(rates, compat_profile=profile)
        ex.validate_moe_projection_cohorts(rates, compat_profile="extended", must_understand=["extended_half_rates"])
    with pytest.raises(ValueError, match="rate"):
        ex.validate_moe_projection_cohorts({(0, 0, "w2"): 1.5}, allow_half_bits=False)


@pytest.mark.parametrize("gated", [True, False])
def test_bucket_limit_counts_distinct_tuples_per_layer(gated):
    rates = {}
    for layer in (0, 1):
        for e, (up, down) in enumerate(((2, 3), (2, 4), (3, 4), (2, 3))):
            rates[layer, e, "w3"], rates[layer, e, "w2"] = up + layer, down
            if gated:
                rates[layer, e, "w1"] = up + layer
    with pytest.raises(ValueError, match=MIXED):
        ex.validate_moe_projection_cohorts(rates, gated=gated, compat_profile="extended")
    policy = dict(gated=gated, compat_profile="extended", must_understand=[MIXED])
    ex.validate_moe_projection_cohorts(rates, **policy, max_buckets_per_layer=3)
    with pytest.raises(ValueError, match="max_buckets_per_layer"):
        ex.validate_moe_projection_cohorts(rates, **policy, max_buckets_per_layer=2)
    for limit in (True, 0, 2):
        with pytest.raises(ValueError, match="max_buckets_per_layer"):
            ex.validate_moe_projection_cohorts({(0, 0, "w2"): 2}, max_buckets_per_layer=limit)


@pytest.mark.parametrize("strategy,key", [("channel", "weight_scale"), ("block", "weight_scale_inv"),
                                          ("block", "weight_scale")])
def test_fp8_scale_name(strategy, key):
    summary = dict(quant_method="exl3", codebook="mul1", format_version="1.0", compat_profile="extended",
                   must_understand=["native_fp8_fp4"])
    stored, tensors, offset = {}, {}, 0
    scales = [129, 1] if strategy == "channel" else [2, 3]
    for name, dtype, shape, size in (("weight", "F8_E4M3", [129, 257], 33153),
                                     (key, "F32", scales, 516 if strategy == "channel" else 24)):
        stored["p." + name] = dict(shape=shape, dtype=dtype, n_bytes=size)
        tensors["p." + name] = dict(shape=shape, dtype=dtype, data_offsets=[offset, offset + size])
        offset += size
    leaf = dict(quant_format="fp8_e4m3", scale_strategy=strategy, block_structure=[128, 128], stored_tensors=stored)
    args = (dict(quantization_config=summary), dict(summary, tensor_storage={"p": leaf}),
            {"model.safetensors": dict(header_len=512, data_size=offset, tensors=tensors)}, {},
            dict(expected_leaves={"p": dict(in_f=257, out_f=129)}))
    if strategy == "block" and key == "weight_scale":
        with pytest.raises(ex.MalformedPqxCheckpointError, match="FP8 block forbids weight_scale"):
            ex.validate_strict_exllamav3_1_7(*args)
    else:
        assert ex.validate_strict_exllamav3_1_7(*args) == ["must_understand: native_fp8_fp4", "p.weight: F8_E4M3"]


def _tensors(rate):
    return dict(trellis=torch.full((8, 8, int(16 * rate)), int(rate), dtype=torch.int16),
                suh=torch.ones(128, dtype=torch.float16), svh=torch.ones(128, dtype=torch.float16),
                mul1=torch.tensor(0x83DCD12D - 2**32, dtype=torch.int32))


class RawCompiler:
    def compile(self, args, pool, keys, **options):
        out, index = Path(args["out_dir"]), {}
        for e in (0, 1):
            file = f"model-{e + 1:05}-of-00002.safetensors"
            data = {f"{n}.{s}": t for n, k in keys.items() if n.startswith(f"{STACK}.{e}.")
                    for s, t in load_file(pool / k.path).items()}
            save_file(data, out / file)
            index.update(dict.fromkeys(data, file))
        (out / compiler.INDEX).write_text(json.dumps(dict(weight_map=index)))


@pytest.fixture
def checkpoint(tmp_path):
    source, pool = tmp_path / "source", tmp_path / "pool"
    source.mkdir()
    (source / "config.json").write_text("{}")
    cache = PqxCache(pool)
    leaves, strict, mixed = {}, {}, {}
    for e in (0, 1):
        for p in ("w1", "w2", "w3"):
            leaf = f"{STACK}.{e}.{p}"
            leaves[leaf] = dict(in_f=128, out_f=128)
            for rate in ([2.5] if p == "w2" else [2, 3] if e else [2]):
                key = CacheKey(leaf, rate, "mul1", "source", "draw", "1.7.4", 0.025, 7, "auto", "ieee_fp32")
                cache.put_tensors(key, _tensors(rate))
                mixed[leaf] = dict(cache_key=key)
                strict.setdefault(leaf, mixed[leaf])
    save_file({n + ".weight": torch.zeros(128, 128, dtype=torch.float16) for n in leaves}, source / "model.safetensors")
    return source, pool, dict(expected_leaves=leaves), strict, mixed


def test_compile_reuses_strict_pool_and_checks_each_mixed_key(tmp_path, checkpoint):
    source, pool, arch, strict, mixed = checkpoint
    out = tmp_path / "mixed"
    compiler.compile_checkpoint(source, pool, mixed, out, arch_info=arch, backend=RawCompiler())
    cfg, qcfg, index = (json.loads((out / f).read_bytes())
                        for f in ("config.json", "quantization_config.json", compiler.INDEX))
    shards, markers, _, _ = compiler.read_checkpoint_headers(out)
    storage = qcfg["tensor_storage"]
    assert (qcfg["quant_method"], qcfg["compat_profile"], qcfg["must_understand"]) == ("exl3", "extended", [MIXED])
    assert ex.derive_required_must_understand(storage) == {MIXED}
    args = cfg, qcfg, shards, markers, dict(arch, index=index)
    assert ex.validate_strict_exllamav3_1_7(*args) == ["must_understand: " + MIXED]
    for e in (0, 1):
        file = f"model-{e + 1:05}-of-00002.safetensors"
        release = load_file(out / file)
        for p in ("w1", "w2", "w3"):
            leaf = f"{STACK}.{e}.{p}"
            raw = load_file(pool / mixed[leaf]["cache_key"].path)
            key = leaf + (".trellis" if p == "w2" else ".ext.trellis")
            assert index["weight_map"][key] == file and key in storage[leaf]["stored_tensors"]
            assert "ext.trellis" not in raw and torch.equal(release[key], raw["trellis"])
            wrong = leaf + (".ext.trellis" if p == "w2" else ".trellis")
            maps = storage[leaf]["stored_tensors"], shards[file]["tensors"], index["weight_map"]
            for mapping in maps:
                mapping[wrong] = mapping.pop(key)
            with pytest.raises(ValueError, match=key):
                ex.derive_required_must_understand(storage)
            with pytest.raises(ex.MalformedPqxCheckpointError, match=key):
                ex.validate_strict_exllamav3_1_7(*args)
            for mapping in maps:
                mapping[key] = mapping.pop(wrong)
    result = compiler.compile_checkpoint(source, pool, strict, tmp_path / "strict", arch_info=arch,
                                         backend=RawCompiler(), strict_only=True)
    assert result["compat_profile"] == ex.COMPAT_STRICT and result["must_understand"] == []
    spec = arch["expected_leaves"][f"{STACK}.0.w2"]
    spec["q_half_bits"] = False
    assert any("requires integer K" in error for error in ex.validate_strict_exllamav3_1_7(*args))
    spec["allow_half_bits"] = True
    with pytest.raises(ex.MalformedPqxCheckpointError, match="disagrees"):
        ex.validate_strict_exllamav3_1_7(*args)


@pytest.mark.parametrize("error", ["cannot end with .ext", "duplicate MoE projection", "collides"])
def test_reject_ambiguous_names_before_backend(tmp_path, checkpoint, error):
    source, pool, arch, _, mixed = checkpoint
    leaves = arch["expected_leaves"]
    if error == "collides":
        key = f"{STACK}.0.w1.ext.trellis"
        leaves[key] = dict(kind="tensor", shape=[1])
        save_file({key: torch.zeros(1)}, source / "model.safetensors")
    elif error.startswith("duplicate"):
        leaves[f"{STACK}.0.w3"]["moe_role"] = (STACK, 0, "gate_proj")
    else:
        leaves["extra.ext"] = dict(shape=[1])

    class Forbidden:
        def compile(self, *args, **kwargs):
            pytest.fail("invalid input reached the backend")

    with pytest.raises(ValueError, match=error):
        compiler.compile_checkpoint(source, pool, mixed, tmp_path / "out", arch_info=arch, backend=Forbidden())


def test_qad_extended_expert_and_norm(tmp_path):
    leaf = f"{STACK}.0.w1"
    data = {f"{leaf}.{k}": v for k, v in _tensors(2).items()}
    key = leaf + ".ext.trellis"
    data[key] = data.pop(leaf + ".trellis")
    path = tmp_path / "leaf.safetensors"
    save_file(data, path)
    assert qad.inspect_trellis_header(path)[leaf].keys["ext.trellis"] == key
    norm, up, gate = "model.layers.0.ffn_norm.weight", f"{STACK}.0.w3.suh", "model.layers.0.feed_forward.gate.weight"
    assert qad.resolve_norm_consumers(norm, [*data, norm, up, gate], expert_count=1) == (leaf + ".suh", up, gate)
    for prefix, suffix in (("foo.ext", "ext.trellis"), ("p", "trellis_ext")):
        bad = {f"{prefix}.{k}": v for k, v in _tensors(2).items()}
        bad[f"{prefix}.{suffix}"] = bad.pop(f"{prefix}.trellis")
        save_file(bad, path)
        with pytest.raises(ValueError):
            qad.inspect_trellis_header(path)


def _units():
    return {f"{STACK}.{e}.{p}": dict(structure="routed_moe", in_features=128, out_features=128)
            for e in (0, 1) for p in ("w1", "w2", "w3")}


def _prices(root, units, formats=(K2, K3), **policy):
    costs = {n: {fmt: dict(b2=1) for fmt in formats} for n in units}
    visits = {n: 1 for n in units}
    pin = write(root, "costs.json", codec.encoded(dict(per_unit=costs, sequences_with_gradient=visits)))
    assemble_pqx_prices(dict(units=units, sensitivity=[pin], **policy), root, root)
    return json.loads((root / "schedule.json").read_bytes())


@pytest.mark.parametrize("tokens,count", [([MIXED], 4), ([SPLIT], 3), ([MIXED, SPLIT], 6)])
def test_extended_price_groups_and_binding(tmp_path, tokens, count):
    units = _units()
    policy = dict(compat_profile="extended", must_understand=tokens)
    schedule = _prices(tmp_path, units, **policy)
    assert (schedule["compat_profile"], schedule["must_understand"]) == ("extended", tokens)
    assert len(schedule["blocks"]) == count
    groups = {frozenset(menu[0]["assignment"]) for menu in schedule["blocks"]}
    if tokens == [MIXED]:
        for e in (0, 1):
            assert {f"{STACK}.{e}.w1", f"{STACK}.{e}.w3"} in groups
            assert {f"{STACK}.{e}.w2"} in groups
    elif tokens == [SPLIT]:
        for p in ("w1", "w2", "w3"):
            assert {f"{STACK}.0.{p}", f"{STACK}.1.{p}"} in groups
    else:
        assert groups == {frozenset([n]) for n in units}
    plan = bind_pqx_problem(schedule, CAPS).plan
    assert plan.scope_digest == codec.sha256(dict(units=units, max_buckets_per_layer=None, **policy))
    reordered = dict(schedule, must_understand=tokens[::-1] + tokens)
    assert bind_pqx_problem(reordered, CAPS).plan.scope_digest == plan.scope_digest
    _, roles = pqx_cohorts(units, True, **policy)
    chosen = {n: K3 if ".1." in n else K2 for n in units}
    if tokens == [MIXED]:
        assert validate_pqx_assignment(chosen, units, roles, True, 1, **policy) == (33816, (33792,))
        with pytest.raises(ValueError, match=SPLIT):
            validate_pqx_assignment(chosen | {f"{STACK}.1.w1": K2}, units, roles, True, 1, **policy)
    elif tokens == [SPLIT]:
        with pytest.raises(ValueError, match=MIXED):
            validate_pqx_assignment(chosen, units, roles, True, 1, **policy)


def test_strict_schedule_and_scope_bytes(tmp_path):
    units = _units()
    schedule = _prices(tmp_path, units, (K2,))
    row = dict(loss="0", phase_ms={"capacity": "0"}, operators=[], scratch_peak=[0], activation_peak=[0],
               sites={}, non_decoded_resident=None, time_source="isolated")
    pair = {n: K2 for n in units if not n.endswith(".w2")}
    down = {n: K2 for n in units if n.endswith(".w2")}
    expected = dict(lane="pqx", byte_scope="pqx_safetensors_v1_payload_bytes", units=units, gated=True,
                    fixed={}, fixed_wire=0, fixed_resident=[0], token_scope="all",
                    blocks=[[dict(row, loss="4", assignment=pair, wire_bytes=18448, resident_bytes=[18432])],
                            [dict(row, loss="2", assignment=down, wire_bytes=9224, resident_bytes=[9216])]])
    assert (tmp_path / "schedule.json").read_bytes() == codec.encoded(expected)
    assert bind_pqx_problem(schedule, CAPS).plan.scope_digest == codec.sha256(units)
    capped = _prices(tmp_path / "capped", units, (K2,), max_buckets_per_layer=1)
    assert capped == dict(expected, max_buckets_per_layer=1)
    assert len(bind_pqx_problem(capped, CAPS).plan.blocks) == 2
    for i, bad in enumerate((dict(max_buckets_per_layer=2), dict(must_understand=[MIXED]),
                             dict(must_understand=()), dict(compat_profile="extended", max_buckets_per_layer=True))):
        with pytest.raises(ValueError):
            _prices(tmp_path / str(i), units, **bad)
        with pytest.raises(CoverageError):
            bind_pqx_problem(schedule | bad, CAPS)


def test_mixed_bucket_limit_needs_whole_layer(tmp_path):
    units = _units()
    schedule = _prices(tmp_path, units, compat_profile="extended", must_understand=[MIXED], max_buckets_per_layer=2)
    assert schedule["max_buckets_per_layer"] == 2
    with pytest.raises(CoverageError, match="whole-layer MoE blocks"):
        bind_pqx_problem(schedule, CAPS)
    chosen = {n: K3 if ".1." in n else K2 for n in units}
    whole = dict(schedule["blocks"][0][0], assignment=chosen, wire_bytes=33816, resident_bytes=[33792])
    schedule["blocks"] = [[whole]]
    plan = bind_pqx_problem(schedule, CAPS).plan
    assert plan.blocks[0][0].assignment == tuple(sorted(chosen.items()))
    with pytest.raises(CoverageError, match="max_buckets_per_layer"):
        bind_pqx_problem(dict(schedule, max_buckets_per_layer=1), CAPS)


def test_half_bit_flags_in_prices_and_assignments(tmp_path):
    units = {"p": dict(structure="dense", in_features=128, out_features=128, q_half_bits=False)}
    policy = dict(compat_profile="extended", must_understand=[MIXED])
    schedule = _prices(tmp_path, units, (K2, HALF), **policy)
    assert [r["assignment"] for r in schedule["blocks"][0]] == [{"p": K2}]
    with pytest.raises(ValueError, match="rate"):
        validate_pqx_assignment({"p": HALF}, units, {}, True, 1, **policy)
    allowed = {"p": dict(units["p"], q_half_bits=True)}
    for fmt in ("EXL3_K4P5", "EXL3_K5P5", "EXL3_K6P5"):
        with pytest.raises(ValueError, match="rate"):
            validate_pqx_assignment({"p": fmt}, allowed, {}, True, 1, **policy)
        with pytest.raises(ValueError, match="rate"):
            _prices(tmp_path / fmt, allowed, (K2, fmt), **policy)
    for i, change in enumerate((dict(allow_half_bits=True), dict(q_half_bits=0), dict(allow_half_bits=1))):
        invalid = {"p": units["p"] | change}
        with pytest.raises(CoverageError, match="half"):
            _prices(tmp_path / f"flags{i}", invalid, **policy)
        with pytest.raises(CoverageError, match="half"):
            bind_pqx_problem(dict(schedule, units=invalid), CAPS)


def test_import_and_bind_without_optional_packages(tmp_path):
    subprocess.run([sys.executable, "-B", "-c", """
import runpy, sys
from pathlib import Path
sys.modules["pqx"] = sys.modules["exllamav3"] = None
ns = runpy.run_path(sys.argv[1])
schedule = ns["_prices"](Path(sys.argv[2]), ns["_units"](), compat_profile="extended", must_understand=[ns["MIXED"]])
assert len(ns["bind_pqx_problem"](schedule, ns["CAPS"]).plan.blocks) == 4
assert not any(k.split(".")[0] in ("pqx", "exllamav3") and v is not None for k, v in sys.modules.items())
""", __file__, str(tmp_path)], check=True, timeout=120)
