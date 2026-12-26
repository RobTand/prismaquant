"""CPU campaign fixtures. One worker prices at most two experts per routed stack."""
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from tessera.fused_frame import pack_fused
from tessera.metadata import FP8_T2, NVFP4_T2
from tessera.serving_plan import validate_serving_plan

from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_campaign_gold import dispatch_labels
from prismaquant.pact_campaign_io import read_pin, write
from prismaquant.pact_campaign_mixed import frame_key
from prismaquant.pact_campaign_plan import deployed, export_plan, format_entry
from prismaquant.pact_campaign_prices import assemble_prices, priced_frame_identities
from prismaquant.pact_campaign_report import _replay_accounting, _replay_owner_index
from prismaquant.pact_campaign_select import unit_structures
from prismaquant.pact_v2_binder import WorkloadCaps, prefill_workload
from prismaquant.pact_v2_schedule_builder import BlockTopology, ModelTopology
from tests.pact_v2_fixtures import BF, D, FP4, FP8
from tests.pact_export_fixtures import codec_json, do_export
from tests.pact_mixed_fixtures import routed_case, trial
from tests.tessera_producer_process import run_producer_script


def test_campaign_metadata_imports(tmp_path):
    run_producer_script(tmp_path, """
import sys
class Wave2C:
    def find_spec(self, name, *args):
        if name in {"tessera.fragment_geometry", "tessera.expert_classes", "tessera.resident_pricing",
                    "tessera.window_geometry", "tessera.window_layout", "prismaquant.pact_v2_mixed_domain"}:
            raise AssertionError("uniform pricing imported a mixed-rate dependency: " + name)
sys.meta_path.insert(0, Wave2C())

from prismaquant import pact_campaign_prices, pact_campaign_plan, pact_campaign_report, pact_campaign_receipt
from tools import pact_runtime_prices
assert "prismaquant.pact_v2_mixed_domain" not in sys.modules
assert pact_campaign_plan.format_entry("TESSERA_E2M1_K2_R1024") == {"grid":"E2M1x2","q256":1024}
assert pact_campaign_plan.manifest_format(dict(family="TESSERA_BF16", roles=[dict(q256=3584)]))[0].endswith("_R3584")
""")


def test_mixed_price_resolves_each_slice_across_aliases(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_mixed as mixed
    from prismaquant.pact_campaign_io import role_digest

    fmt = FP4 + "_R896"
    alias = fmt + "@" + NVFP4_T2
    block = BlockTopology(0, "q", "q", ("q",), "input", "q", candidate_formats=(("a", fmt), ("b", alias)))
    info = dict(roles=[dict(tensor="q.weight", role=r, rows=32, cols=64) for r in ("q", "k")])
    slices = [write(tmp_path, n, data) for n, data in (("first", b"AA"), ("second", b"BBB"))]
    rows = [dict(blob_bytes=r["byte_count"], blob_sha256=r["sha256"], source_wire_sha256=r["sha256"],
                 identity=dict(dense_slice=dict(row_offset=32*i))) for i, r in enumerate(slices)]
    catalog = {fmt: {"q": [dict(r, rel_path=p, identity=r["identity"] | dict(input_global_scale=2.))
                           for r, p in zip(rows, ("first", "absent"))]},
               alias: {"q": [dict(r, rel_path=p) for r, p in zip(rows, ("missing", "second"))]}}
    cost = dict(shape=[64, 64], wire_sha256=role_digest([r["sha256"] for r in slices]))
    reads, hash_file = [], mixed.file_sha256hex
    def read(path, **kwargs):
        reads.append(path.name)
        return hash_file(path, **kwargs)
    monkeypatch.setattr(mixed, "file_sha256hex", read)
    blobs = {}
    def price():
        return mixed.wire_cells("q", info, block, (), catalog, {"q": {fmt: cost, alias: cost}},
                                {}, blobs, directory=tmp_path)
    _, cells, _ = price()
    assert blobs == {("q", fmt): 5, ("q", alias): 5}
    assert [r["cached_blob_sha256"] for r in cells["q", alias][0]] == [r["sha256"] for r in slices]
    assert sorted(reads) == ["absent", "first", "missing", "second"]
    (tmp_path / "second").write_bytes(b"BAD")
    with pytest.raises(ValueError, match="size or digest"):
        price()


def test_wave2c_prices_reframed_export_bytes_against_original_b2(tmp_path):
    from prismaquant.pact_campaign_io import Wave2CRecords, catalog_roles
    from prismaquant.pact_campaign_mixed import wire_cells

    fmt = FP4 + "_R896"
    alias = fmt + "@" + NVFP4_T2
    source_sha = bytes_sha256hex(b"original B2 wire")
    export = write(tmp_path, "q.wire", b"reframed export")
    row = dict(rel_path="q.wire", blob_bytes=15, blob_sha256=export["sha256"], source_wire_sha256=source_sha,
               plane_digest="a"*64, identity=dict(unit="q.weight"))
    document = dict(schema="pact.lfm2_moe.wave2c.shared_export_cache.v1", catalog={fmt: {"q": row}})
    catalog = Wave2CRecords(document)
    assert catalog_roles(catalog, alias, "q") == [row]
    block = BlockTopology(0, "q", "q", ("q",), "input", "q", candidate_formats=(("896", alias),))
    info = dict(roles=[dict(tensor="q.weight", role="q", rows=32, cols=64)])
    costs = {"q": {alias: dict(shape=[32, 64], wire_sha256=source_sha)}}
    blobs = {}
    frames = {("q", alias): len(pack_fused([("q", 32, b"reframed export")]))}
    _, cells, _ = wire_cells("q", info, block, (), catalog, costs, frames, blobs, directory=tmp_path)
    assert blobs["q", alias] == 15 and cells["q", alias][0][0]["cached_blob_sha256"] == export["sha256"]
    costs["q"][alias]["wire_sha256"] = export["sha256"]
    with pytest.raises(ValueError, match="catalog or B2 differs"):
        wire_cells("q", info, block, (), catalog, costs, {}, {}, directory=tmp_path)
    for direct in (row, row | dict(weight_wire_key="b"*64)):
        with pytest.raises(ValueError, match="invalid physical wire"):
            catalog_roles({fmt: {"q": direct}}, fmt, "q")
    catalog[alias] = {}
    with pytest.raises(KeyError):
        catalog_roles(catalog, alias, "q")
    for key in ("blob_sha256", "source_wire_sha256"):
        for bad in ("x"*64, "f"*64):
            catalog[alias]["q"] = row | {key: bad}
            with pytest.raises(ValueError):
                catalog_roles(catalog, fmt, "q")


@pytest.mark.parametrize("tier,count", [("a16",1), ("fp8",2), ("blackwell",3)])
def test_campaign_plan_filters_the_physical_menu(tmp_path, tier, count):
    import torch
    from safetensors.torch import save_file
    from prismaquant.pact_campaign_plan import build_campaign_plan
    model = tmp_path/"model"
    write(model, "config.json", codec.encoded(dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
          num_hidden_layers=1, hidden_size=256)))
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.zeros((256,256), dtype=torch.bfloat16)},
              model/"model.safetensors")
    formats = [BF+"_R3584", FP8+"_R1024", FP4+"_R1024"]
    build_campaign_plan(dict(model=str(model), lane="tessera", tensor_parallel=1, platform_tier=tier,
                        candidate_formats={"dense":formats}), tmp_path, tmp_path/"out")
    block, = codec_json(tmp_path/"out/topology.json")["blocks"]
    assert block["candidate_formats"] == [[fmt,fmt] for fmt in formats[:count]]
    assert codec_json(tmp_path/"out/plan_inputs.json")["platform_tier"] == tier


@pytest.mark.parametrize("family,contract,rates,error", [
    (FP4, NVFP4_T2, (512, 512, 768, 512, 512, 768), None),
    (FP4, NVFP4_T2, (512, 512, 768, 768, 768, 768), None),
    (FP4, NVFP4_T2, (512, 768, 768, 512, 768, 768), "gate"),
    (BF, None, (512, 768, 768, 512, 768, 768), "gate"),
    (BF, None, (2048, 2048, 2304, 2048, 2048, 2304), "routed rung"),
    (FP8, FP8_T2, (512, 512, 832, 512, 512, 832), "fragment rung"),
])
def test_routed_export_capability(tmp_path, family, contract, rates, error):
    module = "model.layers.0.mlp.experts"
    members = [f"{module}.{e}.{role}_proj" for e in range(2) for role in ("gate", "up", "down")]
    choices = {m: f"{family}_R{q}" + (f"@{contract}" if contract else "") for m, q in zip(members, rates, strict=True)}
    if error:
        with pytest.raises(ValueError, match=error):
            do_export(tmp_path, module, choices, routed=True)
    else:
        _, _, exported = do_export(tmp_path, module, choices, routed=True)
        validate_serving_plan(exported)
        assert exported[module]["q256"] == rates[0]
        assert exported[module]["unit_q256"] == {m: q for m, q in zip(members, rates, strict=True) if q != rates[0]}


@pytest.mark.parametrize("second", [BF + "_R768", FP8 + "_R768@" + FP8_T2])
def test_dense_export_refuses_other_family_or_activation(tmp_path, second):
    with pytest.raises(ValueError, match="family or activation"):
        do_export(tmp_path, "qkv", {"q": FP8 + "_R512", "k": second}, routed=False)


@pytest.mark.parametrize("change", ["reversed", "source", "extra", "roles", "legacy-roles"])
def test_qkvz_refuses_foreign_owners_and_slices(tmp_path, change):
    from tests.pact_v2_fixtures import QKVZ, QKVZ_UNITS
    qkv, z = QKVZ_UNITS
    source = {m: m+".weight" for m in QKVZ_UNITS}
    members = list(QKVZ_UNITS)
    groups = [["in_proj_qkv.0", "in_proj_qkv.1", "in_proj_qkv.2"], ["in_proj_z"]]
    if change == "reversed":
        members.reverse()
    if change == "source":
        source[qkv], source[z] = source[z], source[qkv]
    if change == "extra":
        members.append(QKVZ+".unexpected")
        source[members[-1]] = members[-1]+".weight"
        groups.append(["extra"])
    if change == "roles":
        groups = [["in_proj_qkv.0", "in_proj_qkv.1", "in_proj_z"], ["in_proj_qkv.2"]]
    if change == "legacy-roles":
        groups = [["q", "k", "v"], ["z"]]
    fmt = BF+"_R1024"
    topology = dict(blocks=[dict(module=QKVZ, members=members, candidate_formats=[[fmt,fmt]])],fixed_wire_manifest={})
    def put(name, doc):
        return write(tmp_path, name, codec.encoded(doc))
    topo = put("topo", topology)
    plan = dict(topology_sha256=topo["sha256"], source_keys=source, fixed_entries={}, fixed_members={},
                passthrough={}, stacks={}, expert_units={}, producer_modules={QKVZ: QKVZ}, runtime_modules={QKVZ: QKVZ},
                format_entries={fmt:format_entry(fmt)}, shared_files={},
                mixed_specs={QKVZ:dict(kind="dense_mixed",role_names=sum(groups,[]),member_wire_roles=groups)})
    with pytest.raises(ValueError, match="QKVZ"):
        export_plan(dict(plan_inputs=put("plan",plan), topology=topo, assignment=put("mapping",dict.fromkeys(members,fmt))),
                    tmp_path, tmp_path)
    roles = [dict(tensor=source[m],role=r) for m,group in zip(members,groups,strict=True) for r in group]
    reason = "source tensor differs from the plan at " + qkv if change == "source" else "QKVZ"
    with pytest.raises(ValueError, match=reason):
        deployed(plan, topology, {"modules":{QKVZ:dict(roles=roles)}})


def test_routed_export_scale_groups(tmp_path, monkeypatch):
    from tessera import serving_plan

    module = "model.layers.0.mlp.experts"
    members = [f"{module}.{e}.{p}_proj" for e in range(2) for p in ("gate", "up", "down")]
    choices = {m: FP4 + "_R512_S" + ("256" if i < 3 else "16") for i,m in enumerate(members)}
    monkeypatch.setattr("prismaquant.activation_operators.e2m1_per_class_scale_group_k_supported", lambda: False)
    with pytest.raises(ValueError, match="mixed scale_group_k"):
        do_export(tmp_path / "legacy", module, choices, routed=True)
    monkeypatch.setattr("prismaquant.activation_operators.e2m1_per_class_scale_group_k_supported", lambda: True)
    def validate(entries):
        entry = entries[module]
        assert entry["scale_group_k"] == 256
        assert entry["unit_scale_group_k"] == dict.fromkeys(members[3:], 16)
        validate_serving_plan({module: {k:v for k,v in entry.items() if "scale_group_k" not in k}})
    monkeypatch.setattr(serving_plan, "validate_serving_plan", validate)
    plan, topo, _ = do_export(tmp_path, module, choices, routed=True)
    roles = [dict(tensor=m+".weight", role=m.rsplit(".",1)[1], rows=256, cols=256, q256=512,
                  scale_group_k=256, expert=i//3) for i,m in enumerate(members)]
    manifest = dict(modules={module:dict(family="TESSERA_NVFP4", roles=roles, source_layout="unpacked_per_expert")})
    _, assignment = deployed(plan, topo, manifest)
    assert assignment == dict.fromkeys(members, FP4 + "_R512_S256")


@pytest.mark.parametrize("suffixes,default,groups", [
    (("_S256", ""), None, (256, 16)), (("", "_S16"), None, (16, 16)),
    (("", "_S16"), 128, (128, 16)), (("", ""), None, (None, None)),
])
def test_mixed_routed_scale_manifest_round_trip(tmp_path, monkeypatch, suffixes, default, groups):
    """One CPU, 256 MiB. C6 orders these two classes by rate before scale group."""
    from tessera import expert_classes, serving_plan
    from prismaquant.pact_campaign_mixed import modeled_frame, modeled_roles_digest, wire_cells

    module = "model.layers.0.mlp.experts"
    members = tuple(f"{module}.{e}.{p}_proj" for e in range(2) for p in ("gate", "up", "down"))
    fmts = [f"{FP4}_R{q}{s}" for q, s in zip((256, 512), suffixes, strict=True)]
    choices = {m: fmts[i//3] for i, m in enumerate(members)}
    build = expert_classes.build_expert_metadata
    def metadata(rates, *, scale_group_k=None):
        if len(set(groups)) > 1:
            assert scale_group_k == {"w13": [[k, k] for k in groups], "w2": [[k] for k in groups]}
        return build(rates)
    monkeypatch.setattr(expert_classes, "build_expert_metadata", metadata)
    monkeypatch.setattr("prismaquant.activation_operators.e2m1_per_class_scale_group_k_supported", lambda: True)
    monkeypatch.setattr(serving_plan, "validate_serving_plan", lambda entries: validate_serving_plan(
        {module: {k:v for k,v in entries[module].items() if "scale_group_k" not in k}}))
    plan, topo, exported = do_export(tmp_path, module, choices, routed=True, **({"scale_group_k": default} if default else {}))
    entry = exported[module]
    assert entry.get("scale_group_k") == groups[0]
    assert entry.get("unit_scale_group_k", {}) == (dict.fromkeys(members[3:], groups[1]) if groups[0] != groups[1] else {})
    assert entry["unit_q256"] == dict.fromkeys(members[3:], 512)
    roles = [dict(tensor=m+".weight", role=m.rsplit(".", 1)[1], expert=i//3, rows=256, cols=256)
             for i, m in enumerate(members)]
    blob = write(tmp_path, "blob", b"x")
    sha = blob["sha256"]
    catalog = {f: {m: dict(blob_bytes=1, blob_sha256=sha, source_wire_sha256=sha, rel_path="blob",
                            identity=dict(recipe=format_entry(f))) for m in members} for f in fmts}
    costs = {m: dict.fromkeys(fmts, dict(shape=[256,256], wire_sha256=sha)) for m in members}
    block = BlockTopology(0, module, module, members, "input", module, candidate_formats=tuple(zip(fmts, fmts)))
    info = dict(family="TESSERA_NVFP4", structure="routed_moe", roles=roles, source_layout=entry["source_layout"])
    def price():
        return wire_cells(module, info, block, (), catalog, costs, {}, {}, directory=tmp_path)
    _, cells, headers = price()
    served = []
    for role in roles:
        e, p = role["expert"], role["role"]
        row = dict(role, q256=(256,512)[e], storage_expert=e, wire=f"{module}.{e}.{p}.wire",
                   cached_blob_sha256=sha, blob_bytes=len(pack_fused([(p,256,b"x")])))
        if groups[e]:
            row["scale_group_k"] = groups[e]
        served.append(row)
    option = SimpleNamespace(assignment=choices, wire_bytes=sum(r["blob_bytes"] for r in served))
    frame, _ = modeled_frame(option, members, cells, headers, module, 1, default_k=default or 16)
    assert frame["roles_sha256"] == modeled_roles_digest(served)
    assert deployed(plan, topo, dict(modules={module: dict(info, roles=served)}))[1] == choices
    assert all("scale_group_k" not in cells[m, f][0][0] for m, f in choices.items() if "_S" not in f)
    if groups[0] == 256:
        del catalog[fmts[0]][members[0]]["identity"]["recipe"]["scale_group_k"]
        with pytest.raises(ValueError, match="catalog scale_group_k differs"):
            price()


@pytest.mark.parametrize("sidecar", ["embedding", "mtp_plan"])
def test_sidecar_scale_makes_the_body_default_explicit(tmp_path, monkeypatch, sidecar):
    from tessera import serving_plan

    fmt, tensor = FP4 + "_R512_S16", "model.embed_tokens.weight" if sidecar == "embedding" else "mtp.o_proj.weight"
    lookup = dict(format=fmt, entry=format_entry(fmt), tensor=tensor)
    draft = dict(formats={"mtp.o_proj": fmt}, entries={tensor: format_entry(fmt)})
    monkeypatch.setattr(serving_plan, "validate_serving_plan", lambda entries: validate_serving_plan(
        {t: {k:v for k,v in e.items() if k != "scale_group_k"} for t,e in entries.items()}))
    _, _, entries = do_export(tmp_path, "body", {"body": FP4 + "_R512"}, routed=False, scale_group_k=128,
                              **{sidecar: lookup if sidecar == "embedding" else draft})
    assert entries["body.weight"]["scale_group_k"] == 128 and entries[tensor]["scale_group_k"] == 16


def test_qkvz_wire_roles_match_tessera_partition_members():
    from tessera.serving.dense_ownership import partition_members
    from tests.pact_v2_fixtures import QKVZ, QKVZ_UNITS

    native = QKVZ.replace("model.layers", "model.language_model.layers")
    source_keys = {unit: unit.replace("model.layers", "model.language_model.layers") + ".weight" for unit in QKVZ_UNITS}
    members = [source_keys[u] for u in QKVZ_UNITS]
    parts = partition_members(native, members, {members[0]: 8192, members[1]: 4096}, [2048, 2048, 4096, 4096])
    assert tuple(p.role for p in parts) == ("in_proj_qkv.0", "in_proj_qkv.1", "in_proj_qkv.2", "in_proj_z")
    roles = [
        dict(tensor=p.tensor, role=p.role, rows=p.rows, row_offset=p.row_offset, source_rows=8192 if p.tensor == members[0] else 4096,
             cols=2048, padding_rows=p.padding_rows, q256=1024, cached_blob_sha256="a" * 64)
        for p in parts
    ]
    plan = dict(source_keys=source_keys, expert_units={}, fixed_members={},
                producer_modules={QKVZ: native}, runtime_modules={QKVZ: QKVZ})
    topology = dict(blocks=[dict(module=QKVZ, members=list(QKVZ_UNITS))], fixed_wire_manifest={})
    manifest = dict(modules={native: dict(roles=roles, family="TESSERA_BF16")})
    modules, assignment = deployed(plan, topology, manifest)
    assert assignment == dict.fromkeys(QKVZ_UNITS, BF + "_R1024")
    assert [(r["tensor"], r["role"]) for r in modules[QKVZ]["roles"]] == [(p.tensor, p.role) for p in parts]


@pytest.mark.parametrize("shared,seq_len", [(True, 2), (False, 2), (True, 20)],
                         ids=["shared", "unstripped", "prompt-only-multi-chunk"])
def test_qwen4_campaign_prices_two_anchor_arms_and_replays(tmp_path, monkeypatch, shared, seq_len):
    from dataclasses import replace
    from safetensors.torch import save
    import torch
    from prismaquant.commingling_receipt import ComminglingScope, require_pricing_pin
    from prismaquant.pact_campaign_io import role_digest
    from prismaquant import pact_campaign
    from prismaquant.pact_campaign_report import format_mixing_tier_breakdown, report_campaign
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant import pact_campaign_plan as planner
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
    from tests.pact_v2_fixtures import BF16_LAUNCH, QKVZ, QKVZ_UNITS, QWEN4_ARCH, QWEN4_CODE, QWEN4_IMAGE
    from prismaquant.pact_campaign_report import file_ref as file_pin
    from tests.pact_mixed_fixtures import controls
    from tests.pact_timing_fixtures import dense_control_capture, routed_control_capture
    from tessera.serving.dispatch_spec import routed_class_launch_pair

    def put(name, value):
        return write(tmp_path, name, codec.encoded(value))

    def fmt(q):
        return f"{BF}_R{q}"

    head = "lm_head"
    from functools import partial
    from tests.pact_mixed_fixtures import routed_size

    routed_bytes = partial(routed_size, BF)
    moe = "model.layers.0.mlp.experts"
    projections = tuple(f"{moe}.{i}.{p}_proj" for i in (0,1) for p in ("gate","up","down"))
    routed_lane = routed_class_launch_pair("value", uniform=True)
    modules = (moe, QKVZ, head)
    rates = {QKVZ: [1024, 1088], head: [1024, 2560, 3072, 3584], moe: [1024, 768]}
    members = {QKVZ: QKVZ_UNITS, head: [head], moe: projections}
    units = {m: m+".weight" for group in members.values() for m in group}
    shapes = {**dict.fromkeys(projections, [256,256]), QKVZ_UNITS[0]: [8192,256],
              QKVZ_UNITS[1]: [4096,256], head: [256,256]}
    put("model/config.json", dict(architectures=[QWEN4_ARCH], model_type="qwen4_moe", num_hidden_layers=2,
                                  num_experts=2, hidden_size=256, vocab_size=256, moe_intermediate_size=256,
                                  tie_word_embeddings=False))
    shard = write(tmp_path/"model", "model.safetensors", save({
        units[m]:torch.zeros(shape, dtype=torch.bfloat16) for m, shape in shapes.items()}))
    qkvz_wire_roles = ["in_proj_qkv.0", "in_proj_qkv.1", "in_proj_qkv.2", "in_proj_z"]
    specs = {QKVZ:dict(kind="dense_mixed", role_names=qkvz_wire_roles, member_wire_roles=[qkvz_wire_roles[:3], [qkvz_wire_roles[3]]]),
             head:dict(kind="rate_bracket"), moe:[dict(kind="routed_mixed", granularity=g)
                                                   for g in ("per_projection","expert_strata")]}
    menus = {k:[fmt(q) for q in rates[m]] for k,m in (("dense",QKVZ),("routed_moe",moe),(head,head))}
    # R1024 is qualified on the pinned Qwen4 image. The additional head rungs are synthetic CPU evidence.
    resolve_head = planner._head_formats
    def fixture_head(formats, *args):
        assert resolve_head([fmt(1024)], *args) == [fmt(1024)]
        return formats
    with monkeypatch.context() as patch:
        patch.setattr(planner, "_head_formats", fixture_head)
        planner.build_campaign_plan(dict(model="model", tensor_parallel=1, lane="tessera", candidate_formats=menus,
                                    mixed_specs=specs, environment={"serving":{"image":QWEN4_IMAGE}}),
                                    tmp_path, tmp_path/"planned")
    inputs, topology = [file_pin(tmp_path/"planned"/name) for name in ("plan_inputs.json","topology.json")]
    plan, topo = read_pin(tmp_path,inputs), read_pin(tmp_path,topology)
    assert {b["module"]:tuple(b["members"]) for b in topo["blocks"]} == {m:tuple(v) for m,v in members.items()}
    weights = put("source", {shard["path"]:shard["sha256"]})
    mask = torch.tensor([[False, True]] * 2)
    if seq_len == 20:
        mask = torch.zeros(3, seq_len, dtype=torch.bool)
        mask[0, 16:] = True
        mask[2, [1, 17]] = True
    ids = torch.arange(1, 3 + len(mask))[:, None].repeat(1, seq_len)
    tokens = dict(fit_ids=write(tmp_path, "fit_ids", save({"input_ids": ids[:2]})),
                  gate_ids=write(tmp_path, "gate_ids", save({"input_ids": ids[2:], "completion_mask": mask})))
    routes = torch.tensor([[0], [1]]).repeat(2, seq_len // 2, 1)
    route = write(tmp_path, "routes", save({"fit.layers.0.topk_ids": routes}))
    capture = put("route-capture", dict(inputs=dict(**tokens, plan_inputs=inputs, topology=topology,
                  source_files=weights, image=QWEN4_IMAGE), routing_traces=route))
    protocol = dict(route_capture_sha256=capture["sha256"], plan_inputs_sha256=inputs["sha256"], source_files_sha256=weights["sha256"], split="fit",
                    ids_sha256=tokens["fit_ids"]["sha256"], routing_sha256=route["sha256"], reps=8,
                    phases={D:dict(windows=[0], context_length=seq_len)})
    pieces = {QKVZ_UNITS[0]: (("in_proj_qkv.0",2048), ("in_proj_qkv.1",2048), ("in_proj_qkv.2",4096)), QKVZ_UNITS[1]: (("in_proj_z",4096),),
              head: (("logits",256),)}
    for unit in projections:
        pieces[unit] = ((unit.rsplit(".",1)[1], 256),)
    from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar
    from prismaquant.pact_checkpoint_files import wire_census
    from tests.pact_shared_fixtures import shared_unit

    encoded = {q: shared_unit(fmt(q)) for q in set().union(*rates.values())}
    catalog, b2 = {}, {}
    role_rows = {}
    for name in modules:
        for q in rates[name]:
            for u in members[name]:
                offset, records, rows = 0, [], []
                for role, height in pieces[u]:
                    blob, stored, key, _ = encoded[q]
                    digest = bytes_sha256hex(blob)
                    records.append(dict(blob_bytes=len(blob), blob_sha256=digest, source_wire_sha256=digest,
                                        shared_alphabet_sha256=key, rel_path=write(tmp_path, f"blobs/{u}-{role}-{q}", blob)["path"]))
                    if shared:
                        records[-1].update(stored_blob_bytes=len(stored), stored_blob_sha256=bytes_sha256hex(stored))
                    rows.append(dict(role=role, rows=height, cols=256, q256=q, tensor=units[u], row_offset=offset,
                                     source_rows=shapes[u][0], padding_rows=0, cached_blob_sha256=digest,
                                     blob_bytes=len(stored if shared else blob)))
                    offset += height
                catalog.setdefault(fmt(q), {})[u] = records
                role_rows[u,q] = rows
                if name == moe:
                    r, = rows
                    r.update(expert=int(u.split(".")[-2]), group="w2" if r["role"] == "down_proj" else "w13")
                loss = (max(rates[name])-q) * (100 if u == QKVZ_UNITS[1] else 1)
                if name == head:
                    loss = {1024:20000, 2560:1000, 3072:999, 3584:998}[q]
                if name == moe:
                    loss = (1024-q) * (2 if r["role"] == "down_proj" else 1)
                b2.setdefault(u, {})[fmt(q)] = dict(shape=shapes[u], b2=loss,
                    wire_sha256=role_digest([r["source_wire_sha256"] for r in records]))

    def manifest_at(mapping, output=None):
        result = {}
        for name in modules:
            rows = [r for u in members[name] for r in role_rows[u,mapping[u]]]
            if name == moe:
                profiles = [(mapping[projections[i]],mapping[projections[i+2]]) for i in (0,3)]
                ids = sorted(range(2), key=lambda i: profiles[i])
                rows = [r | dict(storage_expert=ids.index(r["expert"]), wire=f"{moe}.{ids.index(r['expert'])}.{r['role']}.wire",
                            blob_bytes=len(pack_fused([(r["role"],r["rows"],bytes(r["blob_bytes"]))]))) for r in rows]
                result[name] = dict(family="TESSERA_BF16", roles=rows, source_layout="unpacked_per_expert",
                                    container_bytes=sum(r["blob_bytes"] for r in rows))
                continue
            frame = pack_fused([(r["role"], r["rows"], bytes(r["blob_bytes"])) for r in rows])
            result[plan["runtime_modules"][head] if name == head else name] = dict(family="TESSERA_BF16", roles=rows, container_bytes=len(frame))
        data, record = checkpoint_sidecar({encoded[q][2]: encoded[q][3] for q in mapping.values()} if shared else {})
        if output:
            frames = {}
            for name, info in result.items():
                groups = ({r["wire"]: [r] for r in info["roles"]} if "source_layout" in info
                          else {name + ".wire_bytes": info["roles"]})
                for key, roles in groups.items():
                    frame = pack_fused([(r["role"], r["rows"], encoded[r["q256"]][int(shared)]) for r in roles])
                    frames[key] = torch.frombuffer(bytearray(frame), dtype=torch.uint8)
            write(output, "model.safetensors", save(frames))
            if shared:
                write(output, SIDECAR_NAME, data)
        return dict(modules=result, **({"shared_alphabets": record} if shared else {}), totals=dict(shared_alphabet_bytes=len(data),
                    on_disk_bytes=sum(v["container_bytes"] for v in result.values()) + len(data)))

    def head_bytes(q):
        # CUDA LANE_FUSED BF16 (value): words + module/role wscales + init + has_init + runs + bdesc + table16.
        return 512*256*(q//256)//8 + 2*256*4 + 256*4 + 4 + 32 + 48*(256//32) + 32768

    arms = {}
    for end, arm in ((0, "mixed"), (0, "lo"), (-1, "hi")):
        assigned = {u: rates[n][end] for n in modules for u in members[n]}
        if arm == "mixed":
            assigned.update({u:768 for u in projections if not u.endswith("down_proj")})
        manifest = manifest_at(assigned, tmp_path/arm)
        wires = wire_census(tmp_path/arm, deployed(plan, topo, manifest)[0], manifest,
                            dict(shared_alphabets=manifest.get("shared_alphabets")))
        ref = put("manifest-"+arm, manifest)
        ops, backings, launches = {}, [], {}
        def own(key, module, name, size):
            backings.append(dict(rank=0, backing=key+name, byte_count=size,
                                 owners=[dict(operator=key, module=module, tensor=name)]))
        own("stock", "norm", "weight", 8)
        times = {QKVZ: 10 if end == 0 else 13, head: 100 if end == 0 else 110, moe: 101 if end == 0 else 100}
        for name in modules:
            q = rates[name][end]
            rungs = [assigned[u] for u in members[name]]
            key = planner.assignment_tag([fmt(r) for r in rungs])+"/"+name
            heights = [shapes[u][0] for u in members[name]]
            lane = routed_lane if name == moe else BF16_LAUNCH
            ops[key] = dict(rank=0, modules=[name], family=BF, structure="routed_moe" if name == moe else "dense", activation_contract="bf16_unquantized",
                quantizer="bf16_unquantized", role_order=members[name], role_rows=heights, columns=256,
                reference_rungs=rungs, alias=name, launches={D: lane})
            launches[name] = dict(symbol=lane[0], decoder=lane[1], policy="TESSERA_BF16:resident",
                platform="sm_121", shape=f"M{1 if name == head else seq_len}:N{512 if name == moe else sum(heights)}:K256", contract="bf16_unquantized", state="served", reason=None)
            if name == moe:
                own(key, name, "stack", routed_bytes([(rungs[0],rungs[2])]*2))
                if arm == "mixed":
                    times[moe] = 98
            elif name == head:
                own(key, name, "native", head_bytes(q))
            else:
                own(key, name, "scale", 3)
                for j in range(4):
                    own(key, name, f"tessera_native.roles.{j}.words", 10+j+(4 if end else 0))
        census = dict(arm=arm, rank=0, operators=ops, measurement=protocol, fixed_modules=["norm"],
                      native_extensions={"fixture.so":"b"*64}, checkpoint_manifest_sha256=ref["sha256"],
                      placement=dict(layout="uniform"), isolated_stream_prime_cycles=2000, backings=backings,
                      resident_cuda_bytes=sum(v["byte_count"] for v in backings), launch_records={D:launches},
                      **wires,
                      runtime=dict(**QWEN4_CODE, packages={}, tp=1, flags={"engine_options":'{"dtype":"bfloat16"}'}, execution_mode="eager", decode_once="0",
                                   contract_sha256=installed_runtime_snapshot().sha256, image_digest=QWEN4_IMAGE.split("@")[1]))
        census_ref = put("census-"+arm, census)
        draw = dict(isolated=times, left={m:times[m] for m in modules[:-1]}, right={m:times[m] for m in modules[1:]},
                    joined={b:times[a]+times[b] for a,b in zip(modules,modules[1:])}, whole=sum(times.values()))
        refs = put("trial-"+arm, dict(census_sha256=census_ref["sha256"], prime_cycles=2000, measurement=protocol,
            rows=[dict(phase=D, rep=i, order=modules, A=draw, B=draw) for i in range(8)]))
        arms[arm] = dict(census=[census_ref], trials=[refs], manifest=ref)
    lane = BF16_LAUNCH
    models = [dict(kind="lane_additive_fused_v1", predicate="executed_lane_and_role_rungs_v1",
        operator=fmt(1024)+"/"+QKVZ, phase=D, lane=lane, reference_tuple=[1024]*2, reference_ticks=10_000_000,
        covered_rungs=[rates[QKVZ]]*2, role_deltas=[controls(lane, [(1024,0), (1088,n*1_000_000)]) for n in (1,2)],
        held_out=[trial(lane, [1088]*2, 13_000_000)], evidence="trials"),
        dict(kind="rate_bracket_v1", predicate="executed_lane_and_rate_bracket_v1", operator=fmt(1024)+"/"+head,
             phase=D, lane=lane, covered_rungs=rates[head], anchor_lo_q256=1024, anchor_hi_q256=3584,
             anchor_lo_ticks=100_000_000, anchor_hi_ticks=110_000_000,
             held_out=[trial(lane, [2560], 106_000_000)], evidence="trials")]
    models.append(dict(kind="routed_class_additive_v1", predicate="executed_lane_and_routed_classes_v1",
        operator=fmt(768)+"/"+moe, phase=D, lane=routed_lane, reference_q256=768, reference_ticks=100_000_000,
        covered_w13_rungs=[768,1024], covered_w2_rungs=[768,1024], class_count_bounds=[1,1], routing_histogram=[seq_len]*2,
        w13_deltas=controls(routed_lane, [(768,0),(1024,3_000_000)]),
        w2_deltas=controls(routed_lane, [(768,0),(1024,-2_000_000)]), class_overhead_ticks=controls(routed_lane,[(1,0)]),
        held_out=[trial(routed_lane,[768,1024]*2,98_000_000)], evidence="trials"))
    stage2 = dict(**tokens, capture_image=QWEN4_IMAGE, route_capture=capture, routing_traces=route, arms=arms, plan_inputs=inputs, topology=topology, source_files=weights,
                  scope=dict(checkpoint_kind="operator_fixture"), image=QWEN4_IMAGE)
    out = tmp_path/"stage2"
    captured_controls = dense_control_capture(fmt(1024)+"/"+QKVZ, D, lane, QKVZ_UNITS,
        [([1024,1024],10_000_000), ([1088,1024],11_000_000), ([1024,1088],12_000_000)])
    captured_controls["routed_controls"] = [routed_control_capture(fmt(768)+"/"+moe,D,routed_lane,768,100_000_000,[
        ("w13",768,100_000_000),("w13",1024,103_000_000),("w2",768,100_000_000),("w2",1024,98_000_000),
        ("class_count",1,100_000_000)])]
    captured_controls["held_out"] = [dict(operator=key,phase=D,kind=kind,lane=pair,trials=[trial(pair,qs,n)]) for
        key,kind,pair,qs,n in ((fmt(1024)+"/"+QKVZ,"lane_additive_fused_v1",lane,[1088,1088],13_000_000),
        (fmt(1024)+"/"+head,"rate_bracket_v1",lane,[2560],106_000_000),
        (fmt(768)+"/"+moe,"routed_class_additive_v1",routed_lane,[768,1024]*2,98_000_000))]
    fit = dict(required_fused_strata=["corner"], fused_evidence={"trials":put("fit-controls", captured_controls)})
    assemble_stage2(stage2 | fit | dict(fused_models=models), tmp_path, out)
    swapped = models[0] | {"role_deltas": models[0]["role_deltas"][::-1]}
    with pytest.raises(ValueError, match="dense control timings differ"):
        assemble_stage2(stage2 | fit | dict(fused_models=[swapped,*models[1:]]), tmp_path, tmp_path/"swapped-controls")
    for name, extra in (("legacy", {}), ("explicit", {"fused_models":[], "required_fused_strata":[]})):
        assemble_stage2(stage2 | extra, tmp_path, tmp_path/name)
    assert (tmp_path/"legacy/commingling_penalties.json").read_bytes() == (tmp_path/"explicit/commingling_penalties.json").read_bytes()
    rec = read_pin(out, codec_json(out/"receipt.pin.json"))
    from copy import deepcopy
    from prismaquant.commingling_receipt import ComminglingReceipt
    for i in range(3):
        changed = deepcopy(rec)
        changed["fused_models"][i]["held_out"][0]["aa_band_ticks"] += 1
        with pytest.raises(ValueError, match="held-out trials differ"):
            ComminglingReceipt.parse(changed, expected_scope=rec["scope"], directory=out)
    changed = deepcopy(rec)
    routed, = [m for m in changed["fused_models"] if m["kind"] == "routed_class_additive_v1"]
    routed["w13_deltas"][1]["delta_ticks"] += 15
    with pytest.raises(ValueError, match="routed control timings differ"):
        ComminglingReceipt.parse(changed, expected_scope=rec["scope"], directory=out)
    changed["fused_models"] = [m for m in rec["fused_models"] if m["kind"] == "rate_bracket_v1"]
    changed["evidence"]["trials"] = write(out,"empty.json",codec.encoded({"dense_controls":[]}))
    with pytest.raises(ValueError, match="missing or duplicate held_out"):
        ComminglingReceipt.parse(changed, expected_scope=rec["scope"], directory=out)
    assert codec_json(tmp_path/"explicit/scope.json")["runtime_image"] == QWEN4_IMAGE
    receipt_ref = dict(codec_json(out/"receipt.pin.json"), path=str(out/"commingling_penalties.json"))
    from prismaquant.pact_campaign_io import campaign_json
    from tools.pact_runtime_measure import capture_price_checks
    from prismaquant.pact_campaign_prices import captured_price_check
    bootstrap = read_pin(tmp_path, arms["lo"]["census"][0])
    head_key = fmt(1024)+"/"+head
    measured = bootstrap | {"operators":{head_key:bootstrap["operators"][head_key]}}
    record = measured["launch_records"][D][head] | {"kind":"dense"}
    measured["launch_records"] = {D:{head:record}}
    snapshot = installed_runtime_snapshot()
    checks = capture_price_checks(campaign_json(snapshot.raw), measured,
                                  {head:{"roles":role_rows[head,1024]}}, plan, QWEN4_IMAGE)
    sealed_scope = ComminglingScope.parse(rec["scope"])
    assert captured_price_check(checks,snapshot.eligibility,sealed_scope,head_key,D,1024,record,QWEN4_IMAGE,1)["agreement"]["agrees"]
    checks[head_key][D][fmt(3712)] = checks[head_key][D][fmt(1024)]
    with pytest.raises(ValueError,match="qualified launch"):
        captured_price_check(checks,snapshot.eligibility,sealed_scope,head_key,D,3712,record,QWEN4_IMAGE,1)
    request = dict(plan_inputs=inputs, topology=topology, receipt=receipt_ref, scope=put("scope", rec["scope"]),
        catalog=put("catalog", {"catalog":catalog}), trial_evidence="trace", platform_tier="blackwell",
        sensitivity=[put("b2", dict(per_unit=b2, plan_inputs_sha256=inputs["sha256"], weights_sha256=shard["sha256"],
            routing_traces_sha256=route["sha256"], fit_ids_sha256=tokens["fit_ids"]["sha256"], total_seqs=2,
            k_probes=1, seed_base=42, seq_len=seq_len, token_scope="fixture", gate_estimator="swiglu_finite_delta_v1", probe_distribution="fixture",
            temperature=1, components=["W", "A", "WA"]))], image=QWEN4_IMAGE,
        runtime_contract=write(tmp_path, "contract", installed_runtime_snapshot().raw))
    prices_dir = tmp_path/"prices"
    def capture_contract(*args, **kwargs):
        return dict(agreement={"agrees":True}, problems=[], platform="sm_121")
    assemble_prices(request, tmp_path, prices_dir, capture_contract, lambda info: None)
    if not shared:
        prices = codec_json(prices_dir/"prices.json")
        assert any("reference_operators" in frame for frame in prices["frames"].values())
        assert not {"alphabet_refs", "alphabet_tables"} & prices.keys()
        # This receipt captures one mixed profile with R768 gates and R1024 down projections.
        measured = dict(zip(projections, [fmt(768), fmt(768), fmt(1024)] * 2))
        for failed, healthy in ((768, 1024), (1024, 768)):
            doc = read_pin(tmp_path, request["sensitivity"][0])
            excluded = {QKVZ_UNITS[0]: fmt(1088), projections[0]: fmt(failed), head: fmt(2560)}
            for unit, f in excluded.items():
                doc["per_unit"][unit][f]["wire_health"] = "lost"
            target = tmp_path / f"escaped-{failed}"
            assemble_prices(request | dict(sensitivity=[put(f"lost-{failed}", doc)]), tmp_path, target, capture_contract, lambda _: None)
            schedule = codec_json(target / "schedule.json")
            assert schedule["wire_health_escapes"] == {u: {f: "lost"} for u, f in excluded.items()}
            assignments = [o["assignment"] for menu in schedule["blocks"] for o in menu]
            assert all(excluded.items().isdisjoint(a.items()) for a in assignments)
            assert dict(zip(QKVZ_UNITS, [fmt(1024), fmt(1088)])) in assignments
            assert dict.fromkeys(projections, fmt(healthy)) in assignments
            assert (measured in assignments) == (failed == 1024)
        return
    from copy import deepcopy
    changed = deepcopy(catalog)
    changed[fmt(2560)][head][0]["blob_bytes"] += 1000
    with pytest.raises(ValueError, match="producer blob size or digest"):
        assemble_prices(request | {"catalog":put("wrong-size", {"catalog":changed})}, tmp_path, tmp_path/"refused-price",
                        capture_contract, lambda info: None)
    prices = codec_json(prices_dir/"prices.json")
    case = dict(workload=asdict(prefill_workload(seq_len)), caps=asdict(WorkloadCaps(None,None,None,None)),
                balanced_selection={}, objective="workload_ms")
    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    reports = {}
    for tier in ("a16", "fp8", "blackwell"):
        path = prices_dir if tier == "blackwell" else tmp_path/tier
        if tier != "blackwell":
            assemble_prices(request | {"platform_tier":tier}, tmp_path, path, capture_contract, lambda info: None)
        campaign_prices = codec_json(path/"prices.json")
        solve = dict(receipt=receipt_ref, scope=request["scope"], schedule=campaign_prices["schedule"],
                     goal="frontier", cases={"balanced":case}, limits={})
        pact_campaign.solve_campaign(solve, tmp_path, path, schedule_base=path)
        report_campaign(dict(prices=file_pin(path/"prices.json"), solved=file_pin(path/"stage3_frontier_summary.json"),
                        track=tier, summary_schema="fixture"), path, path/"report")
        reports[tier] = dict(prices=file_pin(path/"prices.json"), summary=file_pin(path/"report/stage3_frontier_summary.json"))
    differences = format_mixing_tier_breakdown(reports, tmp_path)
    assert set(differences) == set(reports)
    assert all(set(pairs) == set(reports)-{tier} for tier,pairs in differences.items())
    frontier = codec_json(prices_dir/"balanced/frontier.json")
    assert frontier["status"] == "complete", frontier["first_refusal"]
    raw = (prices_dir/"balanced/frontier.json").read_bytes()
    assert frontier["selected_point_id"] == frontier["latency_selection"]["selected_point_id"]
    wanted = dict(zip([*QKVZ_UNITS,head], [fmt(1024),fmt(1088),fmt(2560)], strict=True))
    wanted.update({u:fmt(1024 if u.endswith("down_proj") else 768) for u in projections})
    point, = [p for p in frontier["points"] if p["point_id"] == frontier["selected_point_id"]]
    assert point["assignment"] == wanted
    proof = _replay_accounting(prices, rec, _replay_owner_index(rec), point, bytes_sha256hex(raw))
    assert proof["resident_by_rank"] == [8+53+head_bytes(2560)+routed_bytes([(768,1024)]*2)]
    assert proof["manifest_wire_delta_bytes"] == 0 and proof["census_resident_delta_bytes"] == [0]
    for field, value in (("wire_bytes", point["wire_bytes"]+1), ("resident_by_rank", [0])):
        with pytest.raises(ValueError, match="wire or resident"):
            _replay_accounting(prices, rec, _replay_owner_index(rec), point | {field:value}, bytes_sha256hex(raw))
    key = frame_key(QKVZ,QKVZ_UNITS,wanted)
    bad = prices | {"rank_wire_bytes":prices["rank_wire_bytes"] | {key:{"0":prices["rank_wire_bytes"][key]["0"]+1}}}
    write(prices_dir, "changed-prices", codec.encoded(bad))
    with pytest.raises(ValueError, match="modeled price differs"):
        report_campaign(dict(prices=file_pin(prices_dir/"changed-prices"), solved=file_pin(prices_dir/"stage3_frontier_summary.json"),
                        track="changed",summary_schema="fixture"), tmp_path, tmp_path/"refused")
    export_plan(request | {"assignment":put("selected-assignment.json", wanted)}, tmp_path, tmp_path/"export")
    exported = codec_json(tmp_path/"export/plan.json")
    validate_serving_plan(exported)
    entry = exported[moe]
    assert entry["unit_q256"] == {u:1024 for u in projections if u.endswith("down_proj")}
    manifest = manifest_at({u:entry["unit_q256"].get(u,entry["q256"]) if u in projections else exported[t]["q256"]
                            for u,t in units.items()})
    deployed_modules, actual = deployed(plan, topo, manifest)
    assert proof["shared_alphabets"] == manifest["shared_alphabets"]
    assert actual == wanted and manifest["totals"]["on_disk_bytes"] == point["wire_bytes"] + proof["shared_alphabet_bytes"]
    scope = ComminglingScope.parse(rec["scope"])
    for other in (replace(scope, serving_source_sha256="0"*64),
                  replace(scope, runtime_image="mirror@"+scope.runtime_image_digest)):
        with pytest.raises(ValueError, match="runtime pin"):
            require_pricing_pin(other)
    table = installed_runtime_snapshot().eligibility
    domain = tuple(sorted(set(rates[head]+rates[QKVZ]+rates[moe])))
    cells = [replace(c, covered_rungs_q256=domain, launch_covered_rungs_q256=(domain,))
             for c in table.cells if c.family == BF and c.runtime_image == QWEN4_IMAGE
             and c.covers_rate(1024) and len(c.launch_covered_rungs_q256) == 1]
    fixture = replace(table, cells=tuple(cells))
    exercise_stage4(tmp_path, monkeypatch, request, prices_dir, fixture, scope, point,
                    plan, topo, manifest_at, head_bytes, tokens["gate_ids"], weights,
                    census["runtime"], modules, lane, routed_lane, routed_bytes)
    deployed_modules[QKVZ]["roles"][0]["blob_bytes"] += 1
    with pytest.raises(ValueError, match="modeled frame"):
        priced_frame_identities(prices, deployed_modules)


def test_routed_w2_control_binds_even_when_held_out_uses_reference_w2(tmp_path):
    from prismaquant.commingling_receipt import ComminglingReceipt

    _, ref, _, _, _, _ = routed_case(tmp_path, BF, 2, True)
    receipt = ref.read_json()
    model, = receipt["fused_models"]
    assert model["held_out"][0]["q"][1::2] == [768, 768]
    model["w2_deltas"][1]["delta_ticks"] = 13
    with pytest.raises(ValueError, match="routed control timings differ"):
        ComminglingReceipt.parse(receipt, expected_scope=receipt["scope"], directory=tmp_path)


@pytest.mark.parametrize("observed", [-1, 0, 98])
def test_routed_decode_requires_positive_absolute_w2_control(tmp_path, observed):
    from prismaquant.commingling_receipt import ComminglingReceipt
    from tests.pact_timing_fixtures import pin_timing_capture

    _, ref, _, _, _, _ = routed_case(tmp_path, BF, 2, True)
    raw = ref.read_json()
    model, = raw["fused_models"]
    label = model["evidence"]
    capture = read_pin(tmp_path, raw["evidence"][label])
    row, = [r for r in capture["routed_controls"][0]["observations"] if (r["group"], r["coordinate"]) == ("w2", 1024)]
    row["ticks"] = observed
    model["w2_deltas"][1]["delta_ticks"] = observed - 100
    pin_timing_capture(tmp_path, raw, label, capture)
    if observed <= 0:
        with pytest.raises(ValueError, match="absolute timing"):
            ComminglingReceipt.parse(raw, expected_scope=raw["scope"], directory=tmp_path)
    else:
        receipt = ComminglingReceipt.parse(raw, expected_scope=raw["scope"], directory=tmp_path)
        timing, = receipt.fused_models
        assert timing.ticks_for([(1024,1024),(768,1024)], lane=timing.lane) == 104


@pytest.mark.parametrize("family,granularity,multi", [
    (FP4, "per_projection", False), (FP8, "per_expert", True), (BF, "expert_strata", True),
])
def test_routed_campaign_uses_projected_frames(tmp_path, family, granularity, multi):
    from prismaquant.pact_campaign_mixed import modeled_frame, wire_cells
    from prismaquant.pact_v2_block import BlockOption
    from prismaquant.pact_v2_mixed_domain import RoutedMixedSpec
    from prismaquant.pact_v2_schedule_builder import build_physical_schedule
    from tests.pact_mixed_fixtures import routed_catalog_and_times

    lfm = granularity == "expert_strata"
    receipt, _, (use,), losses, blobs, resident = routed_case(tmp_path, family, 2, multi, lfm=lfm)
    module = use.module
    op = receipt.scope.operators[use.operator]
    fmts = [op.candidate(q) for q in (768,1024)]
    block = BlockTopology(0,module,module,use.members,"input",module,candidate_formats=tuple(zip(("768","1024"),fmts)))
    wire, times = routed_catalog_and_times(receipt, [use], blobs)
    if lfm:
        wire = {(module,fmt):sum(len(pack_fused([(role,256,bytes(blobs[m,fmt]))]))
                                for m,role in zip(use.members,("gate_proj","up_proj","down_proj")*2,strict=True))
                for fmt in fmts}
    roles, catalog, costs = [], {}, {}
    for m in use.members:
        _, expert, projection = m.rsplit(".",2)
        canonical = {"w1":"gate_proj", "w3":"up_proj", "w2":"down_proj"}.get(projection, projection)
        roles.append(dict(role=canonical, expert=int(expert), group="w2" if canonical == "down_proj" else "w13",
                          tensor=m+".weight", rows=256, cols=256))
        for fmt in fmts:
            blob = bytes(blobs[m,fmt])
            sha = bytes_sha256hex(blob)
            catalog.setdefault(fmt,{})[m] = dict(blob_bytes=len(blob), blob_sha256=sha, source_wire_sha256=sha,
                                                  rel_path=write(tmp_path, f"{m}-{fmt}.wire", blob)["path"])
            costs.setdefault(m,{})[fmt] = dict(wire_sha256=sha, shape=[256,256])
    requested = RoutedMixedSpec(granularity)
    parts = {}
    anchors, cells, headers = wire_cells(module, dict(roles=roles, source_layout="unpacked_per_expert"),
        block, [requested], catalog, costs, wire, parts, directory=tmp_path)
    priced = build_physical_schedule(ModelTopology((anchors,),()), receipt, losses, wire, times, mixed_specs={0:requested},
                                     role_blob_bytes=parts, byte_scope="frames")
    option = next(BlockOption.from_json(o) for o in priced.schedule["blocks"][0] if o["time_source"] == "routed_class_additive_v1")
    plan, topo, exported = do_export(tmp_path, module, {m: option.assignment[m] for m in use.members}, routed=True)
    entry = exported[module]
    validate_serving_plan(exported)
    rates = [entry["unit_q256"].get(m, entry["q256"]) for m in use.members]
    matrix = [(rates[i], rates[i+2]) for i in (0,3)]
    assert len(set(matrix)) == (2 if multi else 1) and option.resident_bytes == [resident(matrix)]
    frame, local = modeled_frame(option,use.members,cells,headers,module,1)
    assert local == [option.wire_bytes] and sum(frame["projections"].values()) == option.wire_bytes
    storage_order = sorted(range(2), key=lambda i: matrix[i])
    served_roles = []
    for m, r, q in zip(use.members,roles,rates,strict=True):
        slot = storage_order.index(r["expert"])
        blob = bytes(blobs[m,op.candidate(q)])
        served_roles.append(r | dict(q256=q, cached_blob_sha256=bytes_sha256hex(blob), storage_expert=slot,
            blob_bytes=len(pack_fused([(r["role"],256,blob)])), wire=f"{module}.{slot}.{m.rsplit('.',1)[-1]}.wire"))
    native = {BF:"TESSERA_BF16",FP8:"TESSERA_FP8",FP4:"TESSERA_NVFP4"}[family]
    manifest = dict(modules={module:dict(family=native, activation_contract=op.activation_contract, roles=served_roles,
        source_layout=entry["source_layout"], container_bytes=sum(r["blob_bytes"] for r in served_roles))})
    deployed_modules, assignment = deployed(plan, topo, manifest)
    assert assignment == option.assignment
    key = frame_key(module,use.members,assignment)
    proof = dict(frames={key:frame | dict(operative_scales=None,reference_operators=[use.operator])})
    priced_frame_identities(proof, deployed_modules)
    served_roles[0]["storage_expert"] ^= 1
    with pytest.raises(ValueError, match="modeled frame"):
        priced_frame_identities(proof, deployed_modules)


def exercise_stage4(root, monkeypatch, request, prices_dir, table, scope, point, plan, topology,
                    manifest_at, head_bytes, gate_ids, weights, runtime, modules, lane, routed_lane, routed_bytes):
    import torch
    from prismaquant import pact_campaign_gold as gold, pact_campaign_io as io
    from prismaquant.pact_campaign_report import file_ref
    from prismaquant.pact_campaign_select import select

    original_runtime = io.require_campaign_runtime
    def fixture_runtime(*args, **kwargs):
        _, cells, contract, image = original_runtime(*args, **kwargs)
        return table, cells, contract, image
    monkeypatch.setattr(io, "require_campaign_runtime", fixture_runtime)
    monkeypatch.setattr(gold, "require_campaign_runtime", fixture_runtime)
    monkeypatch.setattr("prismaquant.pact_campaign_control.require_spark_host", lambda: None)
    mixed = point["assignment"]
    moe, body, head = modules
    seq_len = scope.phases[D].context_length
    common = dict(receipt=request["receipt"], gate_ids=gate_ids, source_files=weights,
                  prices=file_ref(prices_dir/"prices.json"), image=request["image"])
    contract = (root/"contract").read_bytes()
    stage3 = codec_json(prices_dir/"stage3_frontier_summary.json")
    case = stage3["cases"]["balanced"]
    proposal = case["points"][point["point_id"]]["proposal"]
    prices = codec_json(prices_dir/"prices.json")
    control = dict.fromkeys(mixed, BF+"_R1024")
    endpoint, = [name for name, e in prices["uniform_endpoints"].items()
                 if set(e["format_by_block"].values()) == set(control.values())]
    arms = []
    for kind, assignment in (("teacher", control), ("uniform", control), ("pact", mixed)):
        out = root / ("gold-"+kind)
        out.mkdir()
        spec = dict(common, kind=kind, arm=kind, checkpoint=str(out), uniform_endpoint=endpoint)
        if kind != "teacher":
            spec["teacher_logits"] = file_ref(root/"gold-teacher/teacher_logits.json")
        if kind == "pact":
            spec.update(case="balanced", point_id=point["point_id"], frontier=file_ref(prices_dir/case["frontier"]["path"]),
                        proposal=file_ref(prices_dir/proposal["path"]))
        rates = {u:int(f.rsplit("_R",1)[1]) for u,f in assignment.items()}
        manifest = manifest_at(rates, out)
        manifest_ref = write(out, "manifest.json", codec.encoded(manifest))
        deployed_modules, actual = deployed(plan, topology, manifest)
        labels = dispatch_labels({m:v["format"] for m,v in deployed_modules.items()}, 1)
        records, inventory = {}, {"norm.weight":8}
        for name, info in deployed_modules.items():
            pair = routed_lane if name == moe else lane
            height = sum(r["rows"] for r in info["roles"])
            records[name] = dict(kind="dense", state="served", reason=None, symbol=pair[0], decoder=pair[1],
                                 platform="sm_121", contract="bf16_unquantized", policy="TESSERA_BF16:resident",
                                 shape=f"M{1 if name == head else seq_len}:N{height}:K256")
        inventory[head] = head_bytes(rates[head])
        inventory[moe] = routed_bytes([(rates[f"{moe}.{i}.gate_proj"],rates[f"{moe}.{i}.down_proj"]) for i in (0,1)])
        inventory[body+".scale"] = 3
        for i, r in enumerate(manifest["modules"][body]["roles"]):
            inventory[body+f".roles.{i}"] = 10+i+4*(r["q256"] == 1088)

        logits = torch.arange(8, dtype=torch.bfloat16) * (0.5 if kind == "uniform" else 1.)
        hidden = logits.repeat(seq_len, 1)
        if kind != "teacher":
            hidden[16:-1] *= 0.75
        sample = SimpleNamespace(token_ids=[7], logprobs=[{7:SimpleNamespace(logprob=logits.float().log_softmax(-1)[7].item())}])
        def score_logits(h):
            launch = records[head] | dict(shape=f"M{len(h)}:N256:K256")
            return h, dict(records={head: launch}, fallback_dispatches=0)
        def forward(windows, *, mode, routes):
            return [dict(rank=0, records=records)], [SimpleNamespace(outputs=[sample])]
        def call(method, **kwargs):
            if method == "inventory":
                return [dict(resident_cuda_bytes=sum(inventory.values()), backings=[
                    dict(rank=0, backing=k, byte_count=v) for k,v in inventory.items()])]
            if method == "extensions":
                return [{"fixture.so":"b"*64}]
            assert method == "logits"
            probe = SimpleNamespace(rank=0, hidden=hidden, score_logits=score_logits)
            return [gold.score_window(probe, **kwargs)]
        def serve(arm):
            gold.served_arm(arm, root, out, plan, deployed_modules, actual, runtime, call, forward, labels,
                            manifest_ref, scope, {}, contract_raw=contract)
        if kind == "uniform":
            invalid = write(root, "gold-teacher/invalid.json", codec.encoded(index | {"schema": "unknown"}))
            with pytest.raises(ValueError, match="teacher window schema"):
                serve(spec | {"teacher_logits": invalid})
            last = root / "gold-teacher" / index["windows"][-1]["path"]
            original = last.read_bytes()
            last.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with pytest.raises(ValueError, match="teacher window digest"):
                serve(spec)
            assert not (out/"arm.json").exists()
            last.write_bytes(original)
        serve(spec)
        if kind == "teacher":
            teacher = logits.double().log_softmax(-1)
            index = codec_json(out/"teacher_logits.json")
            assert index["schema"] == "prismaquant.pact_teacher_logits.v2" and index["stored_dtype"] == "bfloat16"
        else:
            arm = codec_json(out/"arm.json")
            metrics = arm["metrics"]
            assert metrics["eval_mask_scope"] == "completion"
            def kl(scale):
                return (teacher.exp() * (teacher - (logits.double() * scale).log_softmax(-1))).sum().item()
            first = kl(1)
            if seq_len == 20:
                # Targets 1..16 use the first chunk. Targets 17..19 use the second.
                last = kl(0.75)
                assert (metrics["eval_window_count"], metrics["scored_window_count"]) == (3, 2)
                assert metrics["completion_tokens_per_sample"] == [4, 0, 2]
                assert metrics["kl_per_sample"] == pytest.approx([(first + 3 * last) / 4, (first + last) / 2], rel=1e-12)
                assert metrics["kl_mean"] == pytest.approx((first + 2 * last) / 3, rel=1e-12)
                windows = arm["artifact"]["workload_dispatch"]["kl_head"]
                assert [len(ranks[0]["dispatch"]) for ranks in windows] == [3, 3, 3]
            else:
                assert metrics["kl_per_sample"] == [first, first]
                assert metrics["completion_tokens_per_sample"] == [1, 1]
            assert arm["resident_delta_bytes"] == 0
            assert arm["artifact"]["shared_alphabets"] == manifest["shared_alphabets"]
            assert arm["artifact"]["wire_bytes"] + arm["artifact"]["shared_alphabet_bytes"] == manifest["totals"]["on_disk_bytes"]
            arms.append(file_ref(out/"arm.json"))
    selection = dict(arms=arms, mode="best-kl", teacher=file_ref(root/"gold-teacher/arm.json"), scope=request["scope"],
                     prices=common["prices"], frontier_summary=file_ref(prices_dir/"stage3_frontier_summary.json"))
    monkeypatch.delenv("PRISMAQUANT_ACKNOWLEDGE_OUTSTANDING_UNIFORM_CONTROL", raising=False)
    with pytest.raises(ValueError, match="frontier selection failed"):
        select(selection, root, root/"outstanding")
    assert codec_json(root/"outstanding/selection.json")["uniform_control"]["status"] == "outstanding"
    select(selection | {"acknowledge_outstanding_uniform_control":"cpu-mixed-fixture"}, root, root/"selected")
    summary = codec_json(root/"selected/selection.json")
    assert summary["selected"]["label"] == "pact"
    assert summary["uniform_control"]["acknowledged_run"] == "cpu-mixed-fixture"
    assert codec_json(root/"selected/selected_assignment.json")["assignment"] == mixed
    if seq_len == 20:
        # Selection builds this row from the receipt that PactV2ServedValidation.parse accepted.
        pact, = (r for r in codec_json(root/"selected/validation.json")["results"] if r["label"] == "pact")
        arm = read_pin(root, arms[1])
        assert pact["served_validation_receipt_sha256"] == arm["promotion_receipt"]["sha256"]
        receipt = read_pin(root/"gold-pact", arm["promotion_receipt"])
        assert receipt["eval_window_count"] == 3 and receipt["full_vocab_kl_mean"] == pact["kl"] == arm["metrics"]["kl_mean"]
        del arm["artifact"]["workload_dispatch"]["kl_head"][1]
        missing = write(root, "gold-pact/missing.json", codec.encoded(arm))
        with pytest.raises(ValueError, match="incomplete KL head windows"):
            select(selection | {"arms": [arms[0], missing]}, root, root/"missing")


def test_mixed_tp_catalog_cuts_match_mounted_rank_frames(tmp_path):
    import torch
    from safetensors.torch import save_file
    from tessera.export import encode_linear_planes
    from tessera.fused_frame import frame_bytes
    from prismaquant.pact_campaign_wire import _capture_rank_sizes
    from prismaquant.tessera_formats import get_tessera_family
    from tools.pact_runtime_rank_frames import producer_role_rank_sizes, producer_rank_frames

    weights = torch.randn(2, 32, 256, generator=torch.Generator().manual_seed(5877))
    grid = get_tessera_family(BF).payload_grid()
    roles, payload = [], []
    for name, q, weight in zip(("q","k"), (1024,1280), weights, strict=True):
        blob = encode_linear_planes(weight, grid=grid, q256=q, name=name, scale_refit=1)[0].blob
        ref = write(tmp_path, name+".tessera", blob)
        roles.append(dict(tensor=name, role=name, rows=32, cols=256, cached_blob_sha256=ref["sha256"]))
        payload.append((name,32,blob))
    from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar, strip_shared_alphabet
    tables, stored = {}, []
    for role, (name, rows, blob) in zip(roles, payload, strict=True):
        short, digest, tables_value = strip_shared_alphabet(blob)
        tables[digest] = tables_value
        role.update(blob_bytes=len(short))
        stored.append((name, rows, short))
    data, record = checkpoint_sidecar(tables)
    write(tmp_path, SIDECAR_NAME, data)
    write(tmp_path, "tessera_serving_manifest.json", codec.encoded(dict(
        shared_alphabets=record, totals=dict(shared_alphabet_bytes=len(data)))))
    key = "linear.wire_bytes"
    save_file({key:torch.frombuffer(bytearray(pack_fused(stored)),dtype=torch.uint8)}, tmp_path/"model.safetensors")
    write(tmp_path, "config.json", b"{}")
    plan = dict(tensor_parallel=2, rank_shapes={"q":[16,256],"k":[16,256]})
    info = dict(source_roles=roles, member_order=["q","k"], source_module="linear", roles=roles)
    frames = producer_rank_frames(plan, {"linear":info}, tmp_path)
    cuts = list(zip(*(producer_role_rank_sizes(plan,"linear",r["tensor"],r,blob)
                      for r, (_, _, blob) in zip(roles, payload, strict=True)), strict=True))
    pending = [(r["tensor"], r, {"file": r["tensor"] + ".tessera"}) for r in roles]
    _capture_rank_sizes(plan, "linear", tmp_path, pending)
    assert list(zip(*(record["rank_blob_bytes"] for _, _, record in pending), strict=True)) == cuts
    assert [sum(parts)+frame_bytes(("q","k")) for parts in cuts] == [r["linear"][key]["bytes"] for r in frames]
    assert frames[0]["linear"][key]["roles"] != frames[1]["linear"][key]["roles"]
    with pytest.raises(ValueError, match="producer frame blob differs"):
        producer_role_rank_sizes(plan,"linear","q",roles[0] | {"cached_blob_sha256":"0"*64},payload[0][2])


def test_tp_report_rejects_repriced_cuts_with_fixed_catalog_and_receipt(tmp_path):
    from copy import deepcopy
    from prismaquant.pact_campaign_mixed import modeled_frame, wire_cells
    from prismaquant.pact_campaign_report import _replay_sources, _stage3_inputs
    from prismaquant.pact_v2_block import BlockOption
    from prismaquant.pact_v2_mixed_domain import DenseMixedSpec
    from prismaquant.pact_v2_schedule_builder import build_physical_schedule
    from tests.pact_mixed_fixtures import dense_case, dense_catalog, dense_times, seal

    def put(name, document):
        return write(tmp_path, name, codec.encoded(document))

    raw, uses, losses, blobs = dense_case(tmp_path)
    use, = uses
    module, units = use.module, use.members
    scope = raw["scope"]
    scope.update(tensor_parallel=2, rank_ownership=["rank0","rank1"])
    scope["operators"].update({"rank1/"+k:op | {"rank":1} for k,op in scope["operators"].items()})
    raw["resident_inventory"] += [row | {"rank":1, "owners":[o | {"operator":"rank1/"+o["operator"]} for o in row["owners"]]}
                                  for row in raw["resident_inventory"]]
    model, = raw["fused_models"]
    raw["fused_models"].append(model | {"operator":"rank1/"+model["operator"]})
    ref = raw["evidence"]["controls"]
    capture, = read_pin(tmp_path,ref)["dense_controls"]
    raw["evidence"]["controls"] = put("rank-controls", {"dense_controls":[capture,capture | {"operator":"rank1/"+model["operator"]}]})
    trial_capture, = read_pin(tmp_path, raw["evidence"]["trials"])["held_out"]
    raw["evidence"]["trials"] = put("rank-trials", {"held_out":[trial_capture,trial_capture | {"operator":"rank1/"+model["operator"]}]})
    fmts = list(losses[units[0]])
    block = BlockTopology(0,module,module,units,"input",module,candidate_formats=tuple((f.rsplit("_R",1)[1],f) for f in fmts))
    topo = ModelTopology((block,),(),fixed_resident=(0,0))
    topology = put("topology",asdict(topo))
    src = {m:m+".weight" for m in units}
    plan = put("plan", dict(topology_sha256=topology["sha256"],source_keys=src,expert_units={},fixed_members={},
                            producer_modules={module: module}, runtime_modules={module: module}))
    scope["profile_sha256"] = plan["sha256"]
    catalog, combined = {}, {}
    for (unit,fmt), size in blobs.items():
        artifact = write(tmp_path, f"{unit}-{fmt}.wire",bytes(size))
        sha = artifact["sha256"]
        catalog.setdefault(fmt,{})[unit] = dict(rel_path=artifact["path"],source_wire_sha256=sha,blob_sha256=sha,
                                                blob_bytes=size,rank_blob_bytes=[9,10])
        combined.setdefault(unit,{})[fmt] = dict(b2=losses[unit][fmt],wire_sha256=sha,shape=[256,256])
    info = dict(family="TESSERA_BF16",roles=[dict(tensor=src[m],role=m,rows=256,cols=256,q256=1024,
                cached_blob_sha256=catalog[fmts[0]][m]["blob_sha256"]) for m in units])
    for fmt in fmts:
        q = int(fmt.rsplit("_R",1)[1])
        captured = info | {"roles": [r | {"q256": q} for r in info["roles"]]}
        manifest = put("manifest-"+fmt,dict(modules={module:captured}))
        raw["evidence"]["manifest/"+fmt] = manifest
        raw["evidence"]["export/"+fmt] = put("export-"+fmt, dict(manifest_sha256=manifest["sha256"],
            rank_frames=[{module: {module+".wire_bytes": {"bytes": n}}} for n in (62,64)]))
    raw["evidence"]["producer_catalog"] = put("catalog",dict(catalog=catalog,plan_inputs=plan))
    receipt, ref = seal(tmp_path,raw)
    times = dense_times(uses)
    times.update({(phase,"rank1/"+key):value for (phase,key),value in times.items()})
    built = build_physical_schedule(topo,receipt,losses,dense_catalog(uses,blobs),times,byte_scope="frames",
                                    mixed_specs={0:DenseMixedSpec(units)},role_blob_bytes=blobs)
    schedule = write(tmp_path,"schedule",built.raw_bytes)
    inputs = dict(scope=put("scope",scope),receipt=dict(path=str(ref.path),sha256=ref.sha256),
                  catalog=raw["evidence"]["producer_catalog"],topology=topology,plan_inputs=plan)
    _, cells, headers = wire_cells(module,info,block,(),catalog,combined,{},{},degree=2,directory=tmp_path)
    prices = dict(inputs=inputs,input_directory=str(tmp_path),scope_digest=receipt.scope_digest,schedule=schedule,
                  stock=[],fixed_frames={},members={module:list(units)},quantizable_params=131072,frames={},rank_wire_bytes={})
    for row in built.schedule["blocks"][0]:
        option = BlockOption.from_json(row)
        price_key = frame_key(module,units,option.assignment)
        if row["time_source"] == "isolated":
            prices["rank_wire_bytes"][price_key] = {"0":62,"1":64}
            continue
        key = price_key
        frame, local = modeled_frame(option,units,cells,headers,module,2)
        prices["frames"][key] = frame | dict(reference_operators=[u.operator for u in option.operators],
                                            resident_by_rank=option.resident_bytes)
        prices["rank_wire_bytes"][key] = dict(zip(("0","1"),local,strict=True))
    assert prices["rank_wire_bytes"][key] == {"0":62,"1":64}
    def replay():
        _stage3_inputs(prices, tmp_path, _replay_sources(prices, tmp_path), combined, inputs | {"schedule":schedule})
    replay()
    anchor = f"{fmts[0]}/{module}"
    prices["rank_wire_bytes"][anchor]["0"] += 1
    with pytest.raises(ValueError, match="captured rank bytes differ"):
        replay()
    prices["rank_wire_bytes"][anchor]["0"] -= 1
    forged = deepcopy(catalog)
    for group in forged.values():
        for role in group.values():
            role["rank_blob_bytes"][0] += 777
    prices["producer_rank_cuts"] = put("changed-cuts",forged)
    prices["rank_wire_bytes"][key]["0"] = 1616
    with pytest.raises(ValueError,match="modeled price differs"):
        replay()
    prices["inputs"] = inputs | {"catalog":put("changed-catalog",dict(catalog=forged,plan_inputs=plan))}
    with pytest.raises(ValueError,match="catalog differs from Stage 2"):
        replay()


def test_measured_only_tp_campaign_seals_synchronous_rank_time_and_producer_inputs(tmp_path):
    import torch
    from safetensors.torch import save
    from tessera.fused_frame import frame_bytes
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant.pact_campaign_plan import assignment_tag
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
    from prismaquant.pact_v2_binder import PinnedFile, decode_workload, solve_and_publish_v2
    from tests.pact_v2_fixtures import BF16_LAUNCH, op_row
    from tools.pact_runtime_measure import launch_agreement
    from tools.pact_runtime_scales import operative_scales

    def put(name, document):
        return write(tmp_path, name, codec.encoded(document))

    image = ("localhost/prismaquant/spark-vllm-nccl230@sha256:"
             "5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a")
    module = "model.layers.0.self_attn.kv_proj"
    roles = ("k", "v")
    members = [module.replace("kv_proj", role + "_proj") for role in roles]
    formats = {q: f"{BF}_R{q}" for q in (1024, 1088)}
    mixed = {module: dict(kind="dense_mixed", role_names=roles, measured_tuples=[[1088, 1024]])}
    block = BlockTopology(0, module, module, tuple(members), module, module,
                          candidate_formats=tuple((f, f) for f in formats.values()))
    topology = put("topology", asdict(ModelTopology((block,), (), fixed_resident=(5, 5))))
    plan = put("plan", dict(topology_sha256=topology["sha256"], tensor_parallel=2, stacks={}, fixed_members={},
        expert_units={}, producer_modules={module:module}, runtime_modules={module:"language_model." + module},
        mixed_specs=mixed, architectures=["Glm5NextForConditionalGeneration"],
        format_entries={f:format_entry(f) for f in formats.values()}, source_keys={m:m+".weight" for m in members},
        rank_shapes=dict.fromkeys(members,[256,256])))
    cells, costs = {}, {m:{} for m in members}
    for j, (q, fmt) in enumerate(formats.items()):
        cells[fmt] = {}
        for i, member in enumerate(members):
            blob = bytes([i+j+1]) * (20+5*j)
            ref = write(tmp_path, f"wire-{i}-{q}", blob)
            sha = ref["sha256"]
            costs[member][fmt] = dict(b2=1-j, shape=[512,256], wire_sha256=sha)
            cells[fmt][member] = dict(rel_path=ref["path"], source_wire_sha256=sha, blob_sha256=sha,
                                      blob_bytes=len(blob), rank_blob_bytes=[9,10])
    catalog = put("catalog", dict(catalog=cells,plan_inputs=plan))
    fit = write(tmp_path,"fit",save({"input_ids":torch.tensor([[2,3],[3,4]])}))
    gate = write(tmp_path,"gate",save({"input_ids":torch.tensor([[5,6],[6,7]])}))
    files = put("files",{"model.safetensors":"1"*64})
    snapshot = installed_runtime_snapshot()
    runtime = dict(tessera_commit=snapshot.require_exact_pin().commit, image_digest=image.split("@")[1],
                   execution_mode="eager", decode_once="0", tp=2, flags={}, contract_sha256=snapshot.sha256, packages={})
    protocol = dict(source_files_sha256=files["sha256"], split="fit", ids_sha256=fit["sha256"], routing_sha256=None,
                    plan_inputs_sha256=plan["sha256"], phases={"decode":dict(windows=[0],context_length=1)}, reps=8)
    launch = dict(kind="dense", state="served", reason=None, symbol=BF16_LAUNCH[0], decoder=BF16_LAUNCH[1],
                  shape="M1:N512:K256", platform="sm_121", contract="bf16_unquantized", policy="TESSERA_BF16:resident")
    header = frame_bytes(roles)
    arms = {}
    for arm, rungs, ms in (("lo",[1024,1024],10), ("hi",[1088,1088],13), ("pair",[1088,1024],7)):
        frame_roles = []
        for member, role, q in zip(members,roles,rungs,strict=True):
            cell = cells[formats[q]][member]
            frame_roles.append(dict(tensor=member+".weight", role=role, rows=512, cols=256, q256=q,
                                    cached_blob_sha256=cell["blob_sha256"], blob_bytes=cell["blob_bytes"]))
        size = header + sum(role["blob_bytes"] for role in frame_roles)
        info = dict(family="TESSERA_BF16", roles=frame_roles, container_bytes=size)
        manifest = put(arm+"-manifest", dict(modules={module:info}, totals={"on_disk_bytes":size}))
        frames = [{module:{module+".wire_bytes":{"bytes":header+n}}} for n in (18,20)]
        export = put(arm+"-export", dict(manifest_sha256=manifest["sha256"], plan_inputs_sha256=plan["sha256"],
                                         source_files_sha256=files["sha256"], rank_frames=frames))
        records = arms[arm] = dict(manifest=manifest, export_binding=export, census=[], trials=[])
        for rank in range(2):
            prefix = f"rank{rank}/" if rank else ""
            key = prefix + assignment_tag([formats[q] for q in rungs]) + "/" + module
            op = op_row(BF,module,members,rungs,rank=rank,alias=module) | dict(activation_contract="bf16_unquantized",
                quantizer="bf16_unquantized", role_rows=[256,256], columns=256, launches={"decode":BF16_LAUNCH})
            owned = [(key,module,"fixed.scale",3), (prefix+"stock","norm","norm",5)]
            owned += [(key,module,f"tessera_native.roles.{i}.words",10+i+4*(q == 1088)) for i,q in enumerate(rungs)]
            backings = [dict(rank=rank, backing=t, byte_count=n, owners=[dict(operator=k,module=m,tensor=t)])
                        for k,m,t,n in owned]
            census = put(f"{arm}-census-{rank}", dict(arm=arm, rank=rank, placement={"layout":"uniform"}, runtime=runtime,
                operators={key:op}, backings=backings, native_extensions={"fixture.so":"b"*64}, fixed_modules=["norm"],
                resident_cuda_bytes=sum(n for _,_,_,n in owned), wire_container_bytes={module:size},
                rank_wire_bytes={module:header+18+2*rank}, rank_frames_sha256=codec.sha256(frames[rank]),
                export_binding_sha256=export["sha256"], checkpoint_manifest_sha256=manifest["sha256"],
                isolated_stream_prime_cycles=2000, measurement=protocol, launch_records={"decode":{module:launch}}))
            records["census"].append(census)
            elapsed = ms if rank else ms-1
            draw = dict(isolated={module:elapsed}, right={}, left={}, joined={}, whole=elapsed)
            records["trials"].append(put(f"{arm}-trials-{rank}",dict(census_sha256=census["sha256"], prime_cycles=2000,
                measurement=protocol, rows=[dict(phase="decode",rep=i,order=[module],A=draw,B=draw) for i in range(8)])))

    common = dict(plan_inputs=plan, topology=topology, catalog=catalog, image=image)
    out = tmp_path/"stage2"
    request = common | dict(arms=arms, fit_ids=fit, gate_ids=gate, source_files=files,
                            scope={"checkpoint_kind":"operator_fixture"})
    from copy import deepcopy
    foreign = deepcopy(cells)
    row = foreign[formats[1024]][members[0]]
    row.update(source_wire_sha256="c"*64, blob_sha256="c"*64)
    with pytest.raises(ValueError, match="Stage 2 manifest differs"):
        assemble_stage2(request | {"catalog": put("foreign-catalog", dict(catalog=foreign, plan_inputs=plan))},
                        tmp_path, tmp_path/"foreign-stage2")
    assemble_stage2(request, tmp_path, out)
    ref = codec_json(out/"receipt.pin.json")
    receipt = read_pin(out, ref)
    assert receipt["fused_models"] == [] and receipt["scope"]["runtime_image"] == image
    assert receipt["evidence"]["producer_catalog"]["sha256"] == catalog["sha256"]
    mix = assignment_tag([formats[1088],formats[1024]]) + "/" + module
    parsed = ComminglingReceipt.parse(receipt, expected_scope=receipt["scope"], directory=out)
    for key in (mix, "rank1/"+mix):
        assert parsed.whole_tuple_ticks("decode",[(key,module)]) == 7_000_000

    sensitivity = put("b2",dict(per_unit=costs, plan_inputs_sha256=plan["sha256"], weights_sha256="1"*64,
        routing_traces_sha256=None, fit_ids_sha256=fit["sha256"], total_seqs=2, k_probes=1, seed_base=42,
        seq_len=2, token_scope="fixture", gate_estimator="swiglu_finite_delta_v1", probe_distribution="fixture", temperature=1, components=["W", "A", "WA"]))
    inputs = common | dict(scope=put("scope",receipt["scope"]), receipt=ref | {"path":str(out/ref["path"])},
        runtime_contract=write(tmp_path,"contract",snapshot.raw), trial_evidence="trace", sensitivity=[sensitivity])
    assemble_prices(inputs,tmp_path,tmp_path/"prices",launch_agreement,operative_scales)
    schedule = codec_json(tmp_path/"prices/schedule.json")
    option, = [o for o in schedule["blocks"][0] if o["time_source"] == "measured_whole_tuple"]
    def solve(label):
        menu = put(label,schedule)
        return solve_and_publish_v2(receipt=PinnedFile(out/ref["path"],ref["sha256"]), expected_scope=receipt["scope"],
            schedule=PinnedFile(tmp_path/menu["path"],menu["sha256"]), workload=decode_workload(),
            caps=WorkloadCaps(None,None,None,None), objective="decode_ms", goal="frontier")
    point, = [p for p in solve("original")["points"] if p["assignment"] == option["assignment"]]
    assert point["workload_ticks"] == 7_000_000
    uniform, = [o for o in schedule["blocks"][0] if set(o["assignment"].values()) == {formats[1088]}]
    assert uniform["time_source"] == "isolated" and str(uniform["phase_ms"]["decode"]) == "13"
    for row in (option, uniform):
        original = row["phase_ms"]["decode"]
        row["phase_ms"]["decode"] = "1"
        refused = solve("repinned-"+row["time_source"])
        assert refused["status"] == "coverage_error" and "whole-tuple timing differs" in refused["first_refusal"]
        row["phase_ms"]["decode"] = original

    # Both models fit the two uniform arms. Each predicts 1 ms for the captured 7 ms pair.
    from tests.pact_mixed_fixtures import controls
    from tests.pact_timing_fixtures import dense_control_capture, held_out_capture
    qs = [1024,1088]
    for ref_key, ref_tuple, ref_ms, role_ms, controls_ms, held in (
        (mix, [1088,1024], 1, [(9,0),(0,12)], [([1088,1024],1),([1024,1024],10),([1088,1088],13)], ([1024,1088],22)),
        (formats[1024]+"/"+module, [1024,1024], 10, [(0,-9),(0,12)], [([1024,1024],10),([1088,1024],1),([1024,1088],22)], ([1088,1088],13)),
    ):
        models, captures, trials = [], [], []
        for prefix in ("", "rank1/"):
            key = prefix+ref_key
            model = dict(kind="lane_additive_fused_v1",predicate="executed_lane_and_role_rungs_v1",operator=key,
                phase="decode",lane=BF16_LAUNCH,reference_tuple=ref_tuple,reference_ticks=ref_ms*1_000_000,
                covered_rungs=[qs,qs],role_deltas=[controls(BF16_LAUNCH,zip(qs,(t*1_000_000 for t in table))) for table in role_ms],
                held_out=[trial(BF16_LAUNCH,held[0],held[1]*1_000_000)], evidence="trials")
            models.append(model)
            captures.extend(dense_control_capture(key,"decode",BF16_LAUNCH,members,
                [(r,t*1_000_000) for r,t in controls_ms])["dense_controls"])
            trials.append(held_out_capture(model))
        fit_args = dict(fused_models=models, required_fused_strata=["corner"],
                        fused_evidence={"trials":put("cofit-"+str(ref_ms),dict(dense_controls=captures,held_out=trials))})
        with pytest.raises(ValueError, match="modeled time differs from exact capture"):
            assemble_stage2(common | fit_args | dict(arms=arms,fit_ids=fit,gate_ids=gate,source_files=files,
                scope={"checkpoint_kind":"operator_fixture"}), tmp_path, tmp_path/("conflict-"+str(ref_ms)))


def _enable_t2736_multiclass(monkeypatch):
    monkeypatch.setattr("prismaquant.activation_operators._tessera_e2m1_multiclass_capable", lambda: True)


def test_e2m1_multiclass_routed_pricing_compose_and_rdna_refusal(tmp_path, monkeypatch):
    from tessera.metadata import NVFP4_ACTIVATION_CONTRACT
    from prismaquant.commingling_receipt import RoutedClassAdditiveModel, e2m1_multiclass_supported
    from prismaquant.pact_campaign_roles import validate_role_formats
    from prismaquant.pact_v2_mixed_domain import (
        _routed_formula, _routed_total, compose_routed_moe_mixed_options, routed_profiles,
    )
    from tests.pact_mixed_fixtures import routed_catalog_and_times, routed_size

    roles = tuple(f"m.{e}.{p}" for e in range(4) for p in ("gate_proj", "up_proj", "down_proj"))
    rungs = (512, 512, 512, 768, 768, 768, 1024, 1024, 1024, 512, 512, 1024)
    # 0. Pinned v86 Tessera (d4cc54645, T#2736) supports multi-class CUDA E2M1 live; disabling capability fails closed.
    assert e2m1_multiclass_supported()
    with monkeypatch.context() as mp:
        mp.setattr("prismaquant.activation_operators._tessera_e2m1_multiclass_capable", lambda: False)
        assert not e2m1_multiclass_supported()
        with pytest.raises(ValueError, match="experts disagree"):
            routed_profiles(FP4, roles, 256, rungs)
        with pytest.raises(ValueError, match="one expert class"):
            _routed_total(FP4, NVFP4_T2, None, 1, 256, 256, (((512, 512), 2), ((1024, 1024), 2)))
        with pytest.raises(ValueError, match="experts disagree"):
            validate_role_formats({"a": f"{FP4}_R512@{NVFP4_T2}", "b": f"{FP4}_R1024@{NVFP4_T2}"},
                                  matrix=[(512, 512, 512), (1024, 1024, 512)])

    # 1. With live T#2736 capability, routed_profiles & validate_role_formats admit CUDA E2M1 multi-class while refusing gate/up splits.
    assert e2m1_multiclass_supported()
    assert routed_profiles(FP4, roles, 256, rungs) == ((512, 512), (768, 768), (1024, 1024), (512, 1024))
    validate_role_formats({"a": f"{FP4}_R512@{NVFP4_T2}", "b": f"{FP4}_R1024@{NVFP4_T2}"},
                          matrix=[(512, 512, 512), (1024, 1024, 512)])
    with pytest.raises(ValueError, match="gate and up must share"):
        routed_profiles(FP4, roles, 256, (512, 768, 512) + (512, 512, 512) * 3)

    # 2. _routed_total adds exact +4*E bytes (int32 inverse) iff len(classes) > 1 (T1 & T2, 0 B exact).
    for contract in (NVFP4_ACTIVATION_CONTRACT, NVFP4_T2):
        e = 4
        t512 = _routed_total(FP4, contract, None, 1, 256, 256, (((512, 512), e),))
        t1024 = _routed_total(FP4, contract, None, 1, 256, 256, (((1024, 1024), e),))
        t_mix2 = _routed_total(FP4, contract, None, 1, 256, 256, (((512, 512), e // 2), ((1024, 1024), e // 2)))
        assert t512 == routed_size(FP4, [(512, 512)] * e) if contract == NVFP4_T2 else t512 > 0
        assert (t512 + t1024) % 2 == 0 and t_mix2 == (t512 + t1024) // 2 + 4 * e

    # 3. End-to-end routed_case(FP4, multiclass=True) parses & composes multi-class NVFP4_T2 options with +4*E B.
    fp4_mc = tmp_path / "fp4-mc"; fp4_mc.mkdir()
    receipt, ref, uses, losses, blobs, _size = routed_case(fp4_mc, FP4, 4, True)
    op = receipt.scope.operators[uses[0].operator]
    t768 = _routed_total(FP4, NVFP4_T2, None, 1, 256, 256, (((768, 768), 4),))
    t1024 = _routed_total(FP4, NVFP4_T2, None, 1, 256, 256, (((1024, 1024), 4),))
    wire, times = routed_catalog_and_times(receipt, uses, blobs)
    menu = compose_routed_moe_mixed_options(receipt, uses, losses, blobs, granularity="expert_strata",
                                            wire_bytes=wire, isolated_phase_ms=times, max_strata=4)
    assert menu.options
    for opt in menu.options:
        profiles = routed_profiles(FP4, op.role_order, op.columns, [int(opt.assignment[m].split("@")[0].rsplit("_R", 1)[1]) for m in uses[0].members])
        assert len(set(profiles)) == 2 and opt.resident_bytes == (_routed_formula(op, profiles, 1, (("a"*64,)*3,)*4),)
        if profiles.count((768, 768)) == 2 and profiles.count((1024, 1024)) == 2:
            assert opt.resident_bytes == ((t768 + t1024) // 2 + 4 * 4,)

    # 4. RDNA W4A4 keeps single-class refusal in both _routed_formula and RoutedClassAdditiveModel.parse.
    from dataclasses import replace
    rdna_lane = ("tessera::rdna_regdirect_routed_e2m1", "native_rdna_regdirect_routed_e2m1")
    rdna_op = replace(op, activation_contract=NVFP4_ACTIVATION_CONTRACT, launches={D: rdna_lane})
    with pytest.raises(ValueError, match="RDNA W4A4 serves one expert class per stack"):
        _routed_formula(rdna_op, ((768, 768), (1024, 1024), (768, 768), (1024, 1024)), 1)
    rdna_scope = replace(receipt.scope, operators={**receipt.scope.operators, uses[0].operator: rdna_op})
    raw_m = codec_json(ref.path)["fused_models"][0]
    bad_model = raw_m | {
        "lane": list(rdna_lane),
        "w13_deltas": [v | {"lane": list(rdna_lane)} for v in raw_m["w13_deltas"]],
        "w2_deltas": [v | {"lane": list(rdna_lane)} for v in raw_m["w2_deltas"]],
        "class_overhead_ticks": [v | {"lane": list(rdna_lane)} for v in raw_m["class_overhead_ticks"]],
        "held_out": [t | {"lane": list(rdna_lane)} for t in raw_m["held_out"]],
    }
    with pytest.raises(ValueError, match="RDNA E2M1 requires a single expert class"):
        RoutedClassAdditiveModel.parse(bad_model, rdna_scope, receipt.evidence)


def test_fit_routed_class_models_and_join_stage2(tmp_path, monkeypatch):
    from collections import Counter
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_campaign_receipt import assemble_stage2, fit_routed_class_models
    from prismaquant.pact_v2_mixed_domain import _routed_total
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
    from tests.pact_mixed_fixtures import ROUTED_WINDOW_NVFP4_T2
    from tests.pact_v2_fixtures import QWEN4_ARCH, QWEN4_CODE, QWEN4_IMAGE

    _enable_t2736_multiclass(monkeypatch)
    # 1. Standalone deterministic fit_routed_class_models on CUDA E2M1 multi-class (samples_ab_ms).
    fp4_fit = tmp_path / "fp4-fit"; fp4_fit.mkdir()
    receipt, _ref, uses, _losses, _blobs, _size = routed_case(fp4_fit, FP4, 4, True)
    op_key = uses[0].operator
    lane = list(ROUTED_WINDOW_NVFP4_T2)
    def ab(ms, jitter=0.0):
        return {"samples_ab_ms": [[ms - jitter, ms + jitter] if i % 2 == 0 else [ms + jitter, ms - jitter] for i in range(8)]}
    fit_doc = {
        "schema": "prismaquant.routed_class_fit.v1", "evidence_key": "routed_fit",
        "models": [{
            "operator": op_key, "phase": D, "lane": lane, "reference": ab(100.0),
            "w13_controls": {"1024": ab(103.0)}, "w2_controls": {"1024": ab(98.0)},
            "class_controls": {"1": ab(100.0), "2": ab(105.0)},
            "held_out": [{"stratum": "corner", "q": [768, 768, 1024, 768, 1024, 768, 1024, 768], "measurement": ab(107.7, 0.2)}],
        }],
    }
    # Raw samples name no expert tuple, so a multi-class control keeps its projection delta: refused (#6014).
    with pytest.raises(ValueError, match="has no expert tuple q"):
        fit_routed_class_models(fit_doc, tmp_path, scope=receipt.scope, ticks_per_ms=1000)

    # Fail-closed standalone checks: held-out residual, conflicting ref, non-contiguous classes, reserved evidence key.
    for bad, msg in (
        (dict(fit_doc, models=[fit_doc["models"][0] | {"held_out": [{"stratum": "corner", "q": [768, 768, 1024, 768, 1024, 768, 1024, 768], "measurement": ab(120.0, 0.1)}]}]), "exceeds its A/A band"),
        (dict(fit_doc, models=[fit_doc["models"][0] | {"w13_controls": {"768": ab(101.0), "1024": ab(103.0)}}]), "differs from reference_ticks"),
        (dict(fit_doc, models=[fit_doc["models"][0] | {"class_controls": {"1": ab(100.0), "3": ab(108.0)}}]), "contiguous"),
        (dict(fit_doc, evidence_key="isolated"), "invalid routed_class_fit evidence_key"),
    ):
        with pytest.raises(ValueError, match=msg):
            fit_routed_class_models(bad, tmp_path, scope=receipt.scope, ticks_per_ms=1000)

    # 2. Pinned Stage 2 {trials, census, module} arm fit wired end-to-end through join-stage2 (assemble_stage2).
    import torch
    from safetensors.torch import save
    def put(name, doc): return write(tmp_path, name + ".json", codec.encoded(doc))
    moe = "model.layers.0.mlp.experts"
    projs = ("gate_proj", "up_proj", "down_proj")
    members = [f"{moe}.{e}.{p}" for e in range(2) for p in projs]
    fmt = lambda q: f"{FP4}_R{q}@{NVFP4_T2}"
    snap = installed_runtime_snapshot()
    fit_ids = write(tmp_path, "rf_fit.safetensors", save({"input_ids": torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)}))
    gate_ids = write(tmp_path, "rf_gate.safetensors", save({"input_ids": torch.tensor([[5, 6], [7, 8]], dtype=torch.int64)}))
    route = write(tmp_path, "rf_route.safetensors", save({
        "fit.layers.0.topk_ids": torch.tensor([[[0], [1]], [[1], [1]]], dtype=torch.int64),
        "fit.layers.0.topk_weights": torch.ones((2, 2, 1), dtype=torch.float32),
    }))
    weights = put("rf_weights", {"m.safetensors": "a" * 64})
    topo = put("rf_topo", asdict(ModelTopology((BlockTopology(0, "moe", moe, tuple(members), "h", moe,
               candidate_formats=tuple((fmt(q), fmt(q)) for q in (768, 1024))),), (), fixed_resident=(0,))))
    plan_doc = dict(model="m", lane="tessera", architectures=[QWEN4_ARCH], model_type="qwen4_moe",
                    topology_sha256=topo["sha256"], environment={"serving": {"image": QWEN4_IMAGE}}, tensor_parallel=1,
                    shared_files={}, output_head_tensor=None,
                    stacks={moe: dict(layer=0, source=moe, source_layout="out_first_chunked", experts=2)},
                    runtime_modules={moe: moe}, format_entries={fmt(q): dict(grid="E2M1x2", q256=q, activation_contract=NVFP4_T2) for q in (768, 1024)},
                    expert_units={m: dict(tensor=m + ".weight", cols=256) for m in members})
    plan = put("rf_plan", plan_doc)
    capture = put("rf_cap", {"inputs": dict(fit_ids=fit_ids, gate_ids=gate_ids, plan_inputs=plan, topology=topo,
                                            source_files=weights, image=QWEN4_IMAGE), "routing_traces": route})
    protocol = dict(route_capture_sha256=capture["sha256"], source_files_sha256=weights["sha256"], split="fit",
                    ids_sha256=fit_ids["sha256"], routing_sha256=route["sha256"], plan_inputs_sha256=plan["sha256"],
                    phases={D: {"windows": [0], "context_length": 1}}, reps=8)
    rt = dict(**QWEN4_CODE, packages={"tessera": "1.89.0"}, tp=1, flags={"engine_options": '{"dtype":"bfloat16"}'},
              execution_mode="eager", decode_once="0", built_extensions_sha256="d" * 64,
              contract_sha256=snap.sha256, image_digest=QWEN4_IMAGE.split("@")[1])
    def make_arm(tag, profiles, ms, jitter=0.0, *, override_rt=None, override_ext=None, prime=2000,
                 placement=dict(layout="uniform"), arm_name=None, measured_order=None, rank=0):
        measured = protocol if measured_order is None else protocol | measured_order
        rungs = [d if p == "down_proj" else g for g, d in profiles for p in projs]
        op_id = f"{fmt(profiles[0][0])}/{moe}" if len(set(rungs)) == 1 else f"{tag}/{moe}"
        roles = [dict(expert=e, group="w2" if p == "down_proj" else "w13", role=p, tensor=f"{moe}.{e}.{p}.weight",
                      rows=256, cols=256, q256=d if p == "down_proj" else g, blob_bytes=16, cached_blob_sha256="c" * 64)
                 for e, (g, d) in enumerate(profiles) for p in projs]
        man = put(f"rf_man_{tag}", dict(modules={moe: dict(source_layout="out_first_chunked", member_order=members, source_roles=roles, roles=roles,
                                                           container_bytes=96, contract=NVFP4_T2, format=fmt(profiles[0][0]))}, totals=dict(on_disk_bytes=96)))
        op_d = dict(rank=rank, modules=[moe], family=FP4, structure="routed_moe", quantizer=FP4, activation_contract=NVFP4_T2,
                    role_order=members, role_rows=[256] * 6, columns=256, reference_rungs=rungs, alias="h", launches={D: lane})
        stack_bytes = _routed_total(FP4, NVFP4_T2, None, 1, 256, 256, tuple(sorted(Counter(profiles).items())))
        back = [dict(rank=rank, backing="stock", byte_count=8, owners=[dict(operator="stock", module="norm", tensor="weight")]),
                dict(rank=rank, backing="stack", byte_count=stack_bytes, owners=[dict(operator=op_id, module=moe, tensor="stack")])]
        lrec = dict(state="served", reason=None, symbol=lane[0], decoder=lane[1], contract=NVFP4_T2,
                    policy=f"{FP4}:resident", platform="sm_121", shape="M1:N256:K256")
        cen = put(f"rf_cen_{tag}", dict(arm=arm_name or tag, rank=rank, operators={op_id: op_d}, measurement=measured, fixed_modules=["norm"],
                  native_extensions=override_ext or {"fixture.so": "b" * 64}, checkpoint_manifest_sha256=man["sha256"],
                  placement=placement, isolated_stream_prime_cycles=prime, backings=back,
                  resident_cuda_bytes=sum(b["byte_count"] for b in back), launch_records={D: {moe: lrec}},
                  wire_container_bytes={moe: 96}, runtime=override_rt or rt))
        rows = [dict(phase=D, rep=i, order=[moe],
                     A=dict(isolated={moe: ms - jitter if i % 2 == 0 else ms + jitter}, left={}, right={}, joined={}, whole=ms),
                     B=dict(isolated={moe: ms + jitter if i % 2 == 0 else ms - jitter}, left={}, right={}, joined={}, whole=ms)) for i in range(8)]
        tri = put(f"rf_tri_{tag}", dict(census_sha256=cen["sha256"], prime_cycles=prime, measurement=measured, rows=rows))
        return dict(census=[cen], trials=[tri], manifest=man)

    lo_arm = make_arm("lo", [(768, 768), (768, 768)], 100.0)
    hi_arm = make_arm("hi", [(1024, 1024), (1024, 1024)], 101.0)
    w13_arm = make_arm("w13", [(1024, 768), (1024, 768)], 103.0)
    w2_arm = make_arm("w2", [(768, 1024), (768, 1024)], 98.0)
    k2_arm = make_arm("k2", [(768, 768), (1024, 768)], 107.25)
    held_arm = make_arm("held", [(1024, 768), (768, 1024)], 104.25, 0.2)
    src = lambda arm: {"trials": arm["trials"], "census": arm["census"], "module": moe, "manifest": arm["manifest"]}
    base_entry = {
        "operator": f"{fmt(768)}/{moe}", "phase": D, "lane": lane, "reference": src(lo_arm),
        "w13_controls": {"1024": src(w13_arm)}, "w2_controls": {"1024": src(w2_arm)},
        "class_controls": {"1": src(lo_arm), "2": src(k2_arm)},
        "held_out": [{"stratum": "corner", "q": [1024, 768, 768, 1024], "measurement": src(held_arm)}],
    }
    rf_pin = put("rf_spec", {"schema": "prismaquant.routed_class_fit.v1", "models": [base_entry]})
    out = tmp_path / "rf_stage2"
    stage2_spec = dict(fit_ids=fit_ids, gate_ids=gate_ids, capture_image=QWEN4_IMAGE, route_capture=capture, routing_traces=route,
                       arms={"lo": lo_arm, "hi": hi_arm}, plan_inputs=plan, topology=topo, source_files=weights,
                       scope=dict(checkpoint_kind="operator_fixture"), image=QWEN4_IMAGE,
                       required_fused_strata=["corner"], routed_class_fit=rf_pin)
    assemble_stage2(stage2_spec, tmp_path, out)
    rec = read_pin(out, codec_json(out / "receipt.pin.json"))
    parsed_s2 = ComminglingReceipt.parse(rec, expected_scope=rec["scope"], directory=out)
    assert len(parsed_s2.fused_models) == 1 and parsed_s2.fused_models[0].routing_histogram == (1, 3)
    assert parsed_s2.fused_models[0].class_overhead_ticks[2].delta_ticks == 5_000_000
    assert {"routed_fit", "routed_fit/spec"} <= set(rec["evidence"])
    assert {f"routed_fit/manifest/{arm['manifest']['sha256'][:16]}" for arm in (lo_arm, w13_arm, w2_arm, k2_arm, held_arm)} <= set(rec["evidence"])
    # A blocked fit arm whose census and measurement name one real order digest joins (#6014).
    order = {"execution_order_sha256": "e" * 64}
    blocked_arm = make_arm("blocked", [(1024, 768), (1024, 768)], 103.0, measured_order=order,
                           placement=dict(layout="blocked", execution_order={"sha256": "e" * 64}))
    # TP2: two rank files that each match their own measurement but name different execution orders are two
    # runs, and pooling their per-repetition maximum would price a timing neither measured (#6014).
    from dataclasses import replace as replace_scope
    from prismaquant.pact_campaign_receipt import _read_paired_ab_ms
    rank_read = dict(phase=D, lane=lane, op=parsed_s2.scope.operators[f"{fmt(768)}/{moe}"],
                     scope=replace_scope(parsed_s2.scope, tensor_parallel=2), expected_runtime=rt)
    def tp2_source(tag, digests):
        arms = [make_arm(f"{tag}{r}", [(1024, 768), (1024, 768)], 103.0, rank=r, arm_name=tag,
                         measured_order={"execution_order_sha256": d},
                         placement=dict(layout="blocked", execution_order={"sha256": d}))
                for r, d in enumerate(digests)]
        return {"trials": [a["trials"][0] for a in arms], "census": [a["census"][0] for a in arms], "module": moe}
    assert len(_read_paired_ab_ms(tp2_source("tp2same", ("a" * 64,) * 2), tmp_path, **rank_read)[0]) == 8
    with pytest.raises(ValueError, match="ranks come from different runs"):
        _read_paired_ab_ms(tp2_source("tp2mixed", ("a" * 64, "b" * 64)), tmp_path, **rank_read)
    with pytest.raises(ValueError, match="measurement trace digests"):
        _read_paired_ab_ms(src(blocked_arm), tmp_path, phase=D, lane=lane, op=rank_read["op"], scope=parsed_s2.scope,
                           expected_measurement=protocol | {"fit_trace_sha256": "f"*64, "gate_trace_sha256": "b"*64})
    blocked_pin = put("rf_blocked", {"schema": "prismaquant.routed_class_fit.v1",
                                     "models": [base_entry | {"w13_controls": {"1024": src(blocked_arm)}}]})
    assemble_stage2(stage2_spec | {"routed_class_fit": blocked_pin}, tmp_path, tmp_path / "rf_blocked_out")
    # Non-circular verify_controls: raw measured ticks + projection_delta_ticks recorded separately and re-derived.
    fit_ev = read_pin(out, rec["evidence"]["routed_fit"])
    k2_obs, = [r for r in fit_ev["routed_controls"][0]["observations"] if (r["group"], r["coordinate"]) == ("class_count", 2)]
    assert k2_obs["ticks"] == 107_250_000 and k2_obs["projection_delta_ticks"] == 2_250_000 and k2_obs["q"] == [768, 768, 1024, 768]
    k2_obs["projection_delta_ticks"] = 0
    with pytest.raises(ValueError, match="projection delta differs"):
        parsed_s2.fused_models[0].verify_controls(fit_ev, parsed_s2.scope)
    # A k > 1 row without q would charge its projection delta to the class overhead (#6014).
    del k2_obs["q"], k2_obs["projection_delta_ticks"]
    k2_obs["ticks"] = 105_000_000
    with pytest.raises(ValueError, match="has no expert tuple q"):
        parsed_s2.fused_models[0].verify_controls(fit_ev, parsed_s2.scope)

    # Fail-closed Stage 2 checks: runtime/bank drift, binary drift, prime drift, rungs, raw floats, held-out duplicating control.
    bad_rt_arm = make_arm("badrt", [(1024, 768), (1024, 768)], 103.0, override_rt=rt | {"built_extensions_sha256": "e" * 64})
    bad_ext_arm = make_arm("badext", [(1024, 768), (1024, 768)], 103.0, override_ext={"fixture.so": "e" * 64})
    bad_prime_arm = make_arm("badpr", [(1024, 768), (1024, 768)], 103.0, prime=4000)
    order_arm = make_arm("order", [(1024, 768), (1024, 768)], 103.0,
                         placement=dict(layout="blocked", execution_order={"sha256": "f" * 64}))
    # Each placement below names a layout or order digest that a fit arm must not carry.
    bad_placements = {
        "alternating": (dict(layout="alternating"), None), "no_layout": ({}, None),
        "bad_layout": (dict(layout="Alternating"), None), "null_order": (dict(layout="uniform", execution_order=None), None),
        "empty_order": (dict(layout="uniform", execution_order={}), None),
        "short_order": (dict(layout="blocked", execution_order={"sha256": "f" * 63}), {"execution_order_sha256": "f" * 63}),
        "blocked_unordered": (dict(layout="blocked"), None),
        "null_measured": (dict(layout="uniform"), {"execution_order_sha256": None}),
    }
    placement_arms = {k: make_arm(f"pl_{k}", [(1024, 768), (1024, 768)], 103.0, placement=p, measured_order=m)
                      for k, (p, m) in bad_placements.items()}
    other_hi_arm = make_arm("otherhi", [(1024, 768), (1024, 768)], 103.0, arm_name="hi")
    unpinned = {k: v for k, v in src(w13_arm).items() if k != "manifest"}
    held = base_entry["held_out"][0]
    for tag, patch, msg, *spec_patch in (
        ("rt", {"w13_controls": {"1024": src(bad_rt_arm)}}, "census runtime differs from Stage 2 scope"),
        ("ext", {"w13_controls": {"1024": src(bad_ext_arm)}}, "native_extensions at rank 0 differ"),
        ("prime", {"w13_controls": {"1024": src(bad_prime_arm)}}, "does not match its rank census"),
        ("rungs", {"w13_controls": {"1024": src(lo_arm)}}, "arm rungs differ"),
        ("raw", {"w13_controls": {"1024": ab(103.0)}}, "requires pinned"),
        ("dup_q", {"held_out": [{"stratum": "corner", "q": [768, 768, 1024, 768], "measurement": src(k2_arm)}]}, "duplicates a control arm"),
        ("dup_pin", {"held_out": [{"stratum": "corner", "q": [1024, 768, 768, 1024], "measurement": src(k2_arm)}]}, "reuses a control arm"),
        ("order", {"w13_controls": {"1024": src(order_arm)}}, "execution order or Stage 2 arm manifest differs"),
        *((f"placement_{k}", {"w13_controls": {"1024": src(arm)}}, "execution order or Stage 2 arm manifest differs")
          for k, arm in placement_arms.items()),
        ("arm_manifest", {"w13_controls": {"1024": src(other_hi_arm)}}, "execution order or Stage 2 arm manifest differs"),
        ("no_manifest", {"w13_controls": {"1024": unpinned}}, "requires its manifest pin"),
        ("held_pins", {"held_out": [held, held | {"stratum": "tail"}]}, "reuses another held-out trial",
         {"required_fused_strata": ["corner", "tail"]}),
    ):
        bad_pin = put(f"rf_bad_{tag}", {"schema": "prismaquant.routed_class_fit.v1", "models": [base_entry | patch]})
        with pytest.raises(ValueError, match=msg):
            assemble_stage2(stage2_spec | {"routed_class_fit": bad_pin} | dict(*spec_patch), tmp_path, tmp_path / f"rf_bad_{tag}_out")


@pytest.mark.parametrize("order", [("routed_moe", "dense"), ("dense", "routed_moe")])
def test_unit_structures_refuse_conflicting_operator_structures(order):
    ops = {f"op{i}": SimpleNamespace(modules=["m"], structure=s) for i, s in enumerate(order)}
    with pytest.raises(ValueError, match="conflicting structures"):
        unit_structures(ops, {"m": ["u"]})


def test_unit_structures_allow_same_structure_owners_and_skip_unpriced_modules():
    ops = {k: SimpleNamespace(modules=["m", "other"], structure="dense") for k in ("bf16", "e4m3", "e2m1")}
    assert unit_structures(ops, {"m": ["u", "v"]}) == {"u": "dense", "v": "dense"}


def test_adaptive_replay_intersects_captured_rates_with_the_requested_menu(tmp_path):
    from prismaquant.pact_campaign_report import _adaptive_topology, _verified_variant_formats
    def put(name, doc):
        return write(tmp_path, name, codec.encoded(doc))
    fmt = lambda q: BF + f"_R{q}"
    rates = list(map(fmt, (512,640,768,896)))
    topology = put("topology", dict(blocks=[dict(module="m", members=["u"],
                                                  candidate_formats=[[f,f] for f in rates[:3:2]])]))
    plan = dict(topology_sha256=topology["sha256"])
    inputs = dict(continuous=dict(adaptive={}), allowed_formats=rates, topology=topology,
                  plan_inputs=put("plan", plan), image="image")
    doc = dict(schema="prismaquant.pact_continuous_proposals.v1", serving_image="image",
               scope_sha256="s", contract_sha256="c", plan_inputs_sha256=inputs["plan_inputs"]["sha256"],
               qualified_formats={"u":rates}, realized_formats={"m":rates[:3]}, **plan)
    prices = dict(inputs=inputs, input_directory=str(tmp_path), allowed_formats=rates[:3],
                  continuous_proposals=put("round", doc), adaptive_formats=doc["realized_formats"])
    ops = {q:SimpleNamespace(modules=["m"], family=BF, coordinates=(q,), reference_rungs=(q,), candidate=fmt) for q in (512,640,768)}
    bound = SimpleNamespace(scope_digest="s", scope=SimpleNamespace(operators=ops, contract_sha256="c"))
    costs = {"u":dict.fromkeys(rates, {"b2":1})}
    def menu():
        return _adaptive_topology(prices, tmp_path, plan, bound, costs)["blocks"][0]["candidate_formats"]
    assert menu() == [[f,f] for f in rates[:3]]
    assert _verified_variant_formats(prices, set(rates[:3])) == rates[:3]
    costs["u"][rates[1]] = dict(b2=1, wire_health="lost")
    with pytest.raises(ValueError, match="adaptive capture menu differs"):
        menu()
    healthy = rates[:3:2]
    prices["adaptive_formats"] = {"m": healthy}
    prices["continuous_proposals"] = put("healthy", doc | dict(realized_formats=prices["adaptive_formats"]))
    assert menu() == [[f, f] for f in healthy]
    costs["u"][rates[1]] = {"b2": 1}
    prices["adaptive_formats"] = doc["realized_formats"]
    prices["continuous_proposals"] = put("bad", doc | dict(qualified_formats={"u":rates[::2]}))
    with pytest.raises(ValueError, match="unqualified refinement"):
        menu()
