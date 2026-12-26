"""Check PACT package publication with pinned CPU fixtures."""

import os
import re

import numpy as np
import pytest
from safetensors.numpy import save_file

from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_jobs import require_placement
from prismaquant.pact_checkpoint_catalog import CONFIG, WEIGHT_INDEX, CheckpointCatalog, encode_choices, main
from prismaquant.pact_platform_tiers import resolve_platform_tier
from tests.pact_v2_fixtures import BF, FP4, FP8


FORMATS = (FP4 + "_R896", FP8 + "_R1024", BF + "_R1024")
MTP = "mtp.proj.weight"


@pytest.mark.parametrize("sealed", [True, False, None])
def test_merged_export_binds_part_digests_or_internal_sizes(sealed):
    """Size-only exports record output_sizes; sealed and older exports record output_sha256."""
    from prismaquant.pact_campaign_plan import require_merged_partition

    field, values = ("output_sizes", (7, 9)) if sealed is False else ("output_sha256", ("a" * 64, "b" * 64))
    options = {} if sealed is None else dict(verify_digests=sealed)
    parts = [dict(index=i, path=f"part-{i}", **{field: {"model.safetensors": v}}) for i, v in enumerate(values)]
    manifest = dict(export_identity=dict(options=options), merged_from=parts)
    files = {f"part-{i:05d}-model.safetensors": v for i, v in enumerate(values)}
    require_merged_partition(manifest, files)
    require_merged_partition(manifest)
    if sealed is False:  # A release refuses parts that only a size binds.
        with pytest.raises(ValueError, match="digest-sealed"):
            require_merged_partition(manifest, files, require_digests=True)
    else:
        require_merged_partition(manifest, files, require_digests=True)
    other = "output_sha256" if sealed is False else "output_sizes"
    first = next(iter(files))
    # A wrong value or roster, the binding kind that the seal does not name, a bool, or mixed kinds.
    wrong = [dict(files, **{first: values[1]}), {first: values[0]},
             dict.fromkeys(files, "c" * 64) if sealed is False else dict.fromkeys(files, 7),
             dict(files, **{first: True}), dict(files, **{first: "7" if sealed is False else 7})]
    for bad in wrong:
        with pytest.raises(ValueError, match="differ from the export binding"):
            require_merged_partition(manifest, bad)
    for rows, opts in (([{"index": 0, "path": "p", other: {"model.safetensors": values[0]}}], options),
                       (parts, dict(verify_digests=1)), (parts, dict(verify_digests=not sealed if sealed is not None else False)),
                       ([dict(parts[0], **{field: {"model.safetensors": True if sealed is False else "0"}})], options)):
        with pytest.raises(ValueError, match="invalid merged_from"):
            require_merged_partition(dict(export_identity=dict(options=opts), merged_from=rows))
    if sealed is False:
        for size in (0, -1):
            with pytest.raises(ValueError, match="invalid merged_from"):
                require_merged_partition(dict(manifest, merged_from=[dict(parts[0], output_sizes={"model.safetensors": size})]))


@pytest.mark.parametrize("damage", [None, "one-shard", "two-shards", "index", "quantized-body", "fifo", "config-prefix"])
def test_indexed_mtp_source_needs_every_mtp_shard(tmp_path, damage):
    from prismaquant.pact_campaign_offload import mtp_source_identities, passthrough_identity

    shards = {"a.safetensors": ("mtp.a.weight", "body.a.weight"), "b.safetensors": ("mtp.b.weight", "body.b.weight"),
              "c.safetensors": ("mtp.c.weight",)}
    # The default prefixes call model.mtp.* an MTP tensor. The DeepSeek-V4.1 capabilities name only mtp.*.
    config = codec.encoded(dict(architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41")) if (
        damage == "config-prefix") else b'{"architectures": []}'
    if damage == "config-prefix":
        shards["c.safetensors"] += ("model.mtp.d.weight",)
    mapping = {key: name for name, keys in shards.items() for key in keys}
    model, source = tmp_path / "model", tmp_path / "update"
    for root, step in ((model, 1), (source, -1)):
        root.mkdir()
        (root / CONFIG).write_bytes(config)
        (root / WEIGHT_INDEX).write_bytes(codec.encoded(dict(weight_map=mapping)) + b" " * (root == source and damage == "index"))
        for name, keys in shards.items():
            save_file({key: np.arange(4, dtype=np.float16)[::step if key.startswith(("mtp.", "model.mtp.")) else 1].copy()
                       + (root == source and damage == "quantized-body" and key == "body.b.weight") for key in keys},
                      root / name)
    if damage == "fifo":
        (source / "c.safetensors").unlink()
        os.mkfifo(source / "c.safetensors")
    plan = dict(model=str(model), config_sha256=file_sha256hex(model / CONFIG), index_sha256=file_sha256hex(model / WEIGHT_INDEX))
    files = {name: "0" * 64 if damage == "fifo" and name == "c.safetensors" else file_sha256hex(source / name)
             for name in list(shards)[:{"one-shard": 1, "two-shards": 2}.get(damage, 3)]}
    identities = passthrough_identity(model, mapping, ("mtp.a.weight", "mtp.b.weight", "mtp.c.weight", "body.a.weight"))
    override = dict(directory=source.name, revision="e45bb952", files=files)
    args = (plan, tmp_path, override, dict.fromkeys(shards, "pinned"), identities)
    if damage is None:
        stamp, result = mtp_source_identities(*args)
        assert stamp == dict(revision="e45bb952", files=files)
        assert result["body.a.weight"] == identities["body.a.weight"]
        assert all(result[key] == passthrough_identity(source, mapping, (key,))[key] != identities[key]
                   for key in ("mtp.a.weight", "mtp.b.weight", "mtp.c.weight"))
        return
    error = {"index": "config or index differs", "quantized-body": "changes non-MTP tensors ['body.b.weight']",
             "config-prefix": "changes non-MTP tensors ['model.mtp.d.weight']",
             "fifo": "staged input must be a regular file"}.get(damage, "hold every passthrough MTP tensor")
    with pytest.raises(ValueError, match=re.escape(error)):
        mtp_source_identities(*args)


@pytest.mark.parametrize("target", ["int8", "sm_999", "universal", "gfx1200"])
def test_platform_targets_refuse_unknown(tmp_path, capsys, target):
    with pytest.raises(ValueError, match="unknown platform"):
        resolve_platform_tier(target)
    with pytest.raises(SystemExit, match="2"):
        main([str(tmp_path), "select", "--budget", "30", "--platform", target])
    assert "--platform" in capsys.readouterr().err


DENSE = "model.layers.0.self_attn.qkv_proj"
T2 = "@e2m1_group16_ue4m3_dynamic_t2"


def _dense_rates(q, k, family=BF):
    return {DENSE.replace("qkv_proj", role): f"{family}_R{rate}"
            for role, rate in (("q_proj", q), ("k_proj", k))}


def test_stage2_requires_one_menu_family_and_contract_per_block():
    mixed = _dense_rates(1088, 1024, FP8)
    units = list(mixed)
    menu = [*mixed.values(), FORMATS[2], "D_R832"]
    block = dict(module=DENSE, members=units, candidate_formats=[(fmt, fmt) for fmt in menu])
    for fmt in menu:
        assert require_placement([block], {}, "uniform", dict.fromkeys(units, fmt), "arm") == (
            "uniform", {fmt.split("_R")[0]: 1})
    assert require_placement([block], {}, "uniform", mixed, "arm") == ("uniform", {FP8: 1})
    for formats in (mixed | {units[1]: FORMATS[2]}, dict.fromkeys(units, BF + "_R3072")):
        with pytest.raises(ValueError, match="assignment outside"):
            require_placement([block], {}, "uniform", formats, "arm")


@pytest.mark.parametrize("collision", ["ignored", "declared"])
def test_qwen4_targets_must_be_distinct_after_mapping(collision):
    from prismaquant.pact_campaign_roles import validate_serving_targets

    producer = "model.language_model.layers.0.self_attn.qkv_proj"
    runtime = "language_model.model.layers.0.self_attn.qkv_proj"
    targets = [producer, runtime] if collision == "declared" else [producer]
    config = dict(config_groups={name: {"targets": [name]} for name in targets},
                  ignore=[runtime] if collision == "ignored" else [])
    reason = "same runtime module" if collision == "declared" else "both declared and ignored"
    from types import SimpleNamespace
    contract = SimpleNamespace(construction_entry=lambda architectures: architectures[0],
                               vllm_module_name=lambda entry, name: runtime if name == producer else name)
    with pytest.raises(ValueError, match=reason):
        validate_serving_targets(config, dict.fromkeys(targets), architectures=["Qwen4MoeForConditionalGeneration"],
                                 contract=contract)


def test_changed_expert_and_header_charge_whole_file(tmp_path):
    import hashlib
    from prismaquant.pact_campaign_package import _stable_shard
    from prismaquant.pact_checkpoint_reuse import revision_reuse

    files, recipes, before = {}, {}, None
    for revision, values, suffix in (("one", (b"aa", b"zz"), "weight"), ("two", (b"aa", b"zy"), "weight"),
                                     ("three", (b"aa", b"zy"), "renamed")):
        source = tmp_path / revision
        source.write_bytes(b"".join(values))
        parts = {f"experts.{i}.{suffix}": (dict(dtype="U8", shape=[2]), (source, 2*i, 2*i+2)) for i in range(2)}
        name = revision + ".safetensors"
        _, record = _stable_shard(tmp_path / name, parts)
        raw = (tmp_path / name).read_bytes()
        assert record == dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        assert raw != before
        before = raw
        files[revision] = {name: record}
        roles = [dict(cached_blob_sha256=hashlib.sha256(v).hexdigest()) for v in values]
        recipes[name] = dict(modules={"routed": dict(roles=roles)})
    summary = revision_reuse(files, recipes, {"stack": list(files)})["release_ladders"]["stack"]
    sizes = [next(iter(rev.values()))["bytes"] for rev in files.values()]
    assert summary["adjacent_new_file_bytes"] == sizes[1:]
    assert summary["unique_packaged_bytes"] == sum(sizes) and summary["shared_file_percent"] == 0
    assert summary["distinct_wire_digests"] == 3 and summary["release_role_incidences"] == 6


def test_catalog_requires_device_support_for_the_selected_operator():
    catalog = object.__new__(CheckpointCatalog)
    catalog.components = {"mtp": {"refusal": None}, "base": {"shards": []}, "ple": {"shards": []}}
    catalog.common_args = catalog.text_engine_args = ()
    catalog.resident = {"blackwell": [32], "fp8": [32]}
    catalog.choice_width = 1
    catalog.menus = [[(0, 0, 16, 32, 7)]]
    catalog.formats = [FP8 + "_R1024"]
    catalog.names = ["weight.safetensors"]
    catalog.allowed = dict.fromkeys(catalog.resident, catalog.formats)
    catalog.fixed_formats, catalog.mixed_formats = {}, {}
    catalog.index = {"tiers": {}}
    catalog.table = {"blocks": {"proj": catalog.menus[0]},
                     "frontiers": dict.fromkeys(catalog.resident, [(32, 7, encode_choices([0], 1))])}
    for edition in catalog.resident:
        assert catalog.select(32, edition).formats == ("PQ_FP8_R1024",)
    with pytest.raises(ValueError, match="supported_operators"):
        catalog.select(32, "gb10")
    with pytest.raises(ValueError, match="proj: sm_121 lacks verified support"):
        catalog.select(32, "gb10", supported_operators={})
    support = {(FP8, "fp8_per_token_dynamic"): ("sm_121",)}
    assert catalog.select(32, "gb10", supported_operators=support).shards == ("weight.safetensors",)
