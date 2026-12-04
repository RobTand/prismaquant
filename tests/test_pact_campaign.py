from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_io import campaign_json, write
from prismaquant.pact_campaign_offload import arm_view, body_source
from prismaquant.pact_campaign_plan import shared_files
from prismaquant.pact_campaign_probe import measure_b2


def test_frozen_independent_projection_b2_and_missing_cotangent():
    from prismaquant.kl_fisher import fisher_probe_scalar

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding.from_pretrained(torch.eye(3))
            self.ple = torch.nn.Linear(3, 3, bias=False)
            with torch.no_grad():
                self.ple.weight.copy_(torch.eye(3))
            self.ple.requires_grad_(False)

        def forward(self, input_ids, use_cache):
            rows = self.emb(input_ids)
            ple = self.ple(rows)
            return SimpleNamespace(logits=rows + (ple.detach() if disconnect else ple))

    model = Teacher()
    fmt = "TESSERA_BF16_K1_R1024"
    fit = torch.tensor([[0, 1], [1, 2]])
    renders = {("ple", fmt): torch.zeros(3, 3)}
    disconnect = False
    values, seen = measure_b2(model, fit, {"ple": model.ple}, None, None, renders, (fmt,), {}, 2, 5774)
    expected = 0.
    for i, ids in enumerate(fit):
        rows = model.emb(ids).unsqueeze(0)
        output = rows.clone().requires_grad_()
        for seed in (5774, 5775):
            scalar = fisher_probe_scalar(rows + output, seed=seed, token_scope="all", distribution="rademacher",
                                        global_row_offset=i, token_count_override=fit.numel())
            g, = torch.autograd.grad(scalar, output)
            expected += float((g * rows).sum().square()) / 4
    assert expected > 0 and values["ple", fmt] == pytest.approx(expected)
    assert seen == {"ple": 2}
    disconnect = True
    with pytest.raises(ValueError, match="no gradient"):
        measure_b2(model, fit, {"ple": model.ple}, None, None, renders, (fmt,), {}, 2, 5774)


def test_offload_split_source_and_arm_view(tmp_path):
    src, shared, body, view = [tmp_path / k for k in ("src", "shared", "body", "view")]
    for d in (src, shared, body, view):
        d.mkdir()
    ngram = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    x = torch.tensor([17., 19.], dtype=torch.bfloat16)
    save_file(dict(ngram=ngram, weight=x), src / "mixed.safetensors")
    write(src, "model.safetensors.index.json", codec.encoded(dict(weight_map=dict.fromkeys(("ngram", "weight"), "mixed.safetensors"))))
    shard = shared / "rows.safetensors"
    save_file(dict(ngram=ngram), shard)
    index = write(shared, "ngram.index.json", codec.encoded(dict(weight_map=dict(ngram=shard.name))))
    sums = write(shared, "sums.json", codec.encoded({shard.name: file_sha256hex(shard)}))
    mapping, files = shared_files(dict(index=index, sha256sums=sums), shared, dict(ngram=dict(shape=[3, 4])))
    plan = dict(model=str(src), shared_files=dict(files=files, weight_map=mapping, payload_bytes=24))
    write(src, "config.json", b'{"model_type":"fixture"}')
    plan.update(index_sha256=file_sha256hex(src/"model.safetensors.index.json"), fixed_source_bytes={"weight":4, "ngram":24}, config_sha256=file_sha256hex(src/"config.json"))
    spec = dict(plan_inputs=write(tmp_path, "plan.json", codec.encoded(plan)), source_files=write(
        tmp_path, "source-files.json", codec.encoded({"mixed.safetensors":file_sha256hex(src/"mixed.safetensors")})))
    body_source(spec, tmp_path, body)
    import os
    os.link(src/"config.json",body/"config.json")
    idx = "model.safetensors.index.json"
    body_index = campaign_json((body / idx).read_bytes())
    assert body_index == dict(metadata=dict(total_size=4), weight_map=dict(weight="mixed.safetensors"))
    arm_view(dict(**spec, body=str(body), shared_proof=dict(path=str(body/"shared_proof.json"), sha256=file_sha256hex(body/"shared_proof.json")), body_index=dict(path=idx, sha256=file_sha256hex(body / idx))), tmp_path, view)
    assert campaign_json((view / idx).read_bytes()) == dict(metadata=dict(total_size=28),
        weight_map=dict(weight="mixed.safetensors",ngram="rows.safetensors"))
    assert Path(campaign_json((view / "mounts.json").read_bytes())[shard.name]["source"]).samefile(shard)
    from prismaquant.pact_campaign_jobs import jobs
    topo = write(tmp_path, "topology.json", codec.encoded({"blocks":[]}))
    job_plan = write(tmp_path, "job-plan.json", codec.encoded(plan | dict(tensor_parallel=1,topology_sha256=topo["sha256"])))
    mount_file = view/"mounts.json"
    mount_pin = dict(path=str(mount_file), sha256=file_sha256hex(mount_file))
    jobs(dict(stage="stage2", plan_inputs=job_plan, topology=topo, work_dir=str(tmp_path/"work"),
        measurement={"checkpoint_mounts":mount_pin}, image="fixture@sha256:"+"0"*64,
        arms={"baseline":{"checkpoint":"/checkpoint"}}),tmp_path,tmp_path/"jobs",tmp_path/"jobs")
    job, = campaign_json((tmp_path/"jobs/jobs.json").read_bytes())
    assert job["name"] == "stage2-baseline" and job["argv"][-1] == str(tmp_path/"work/stage2-baseline")
    assert {(m["source"], m["destination"],tuple(m["options"])) for m in job["mounts"]} == {
        (str(path),"/checkpoint/"+name,("bind","ro")) for name,path in (
            (idx,view/idx),("config.json",body/"config.json"),("mixed.safetensors",body/"mixed.safetensors"),(shard.name,shard))}
    # The serving head has the same shape and byte count after substitution.
    save_file(dict(weight=x.flip(0)), body/"mixed.safetensors")
    with pytest.raises(ValueError, match="body|passthrough"):
        arm_view(dict(**spec, body=str(body), shared_proof=dict(path=str(body/"shared_proof.json"),
            sha256=file_sha256hex(body/"shared_proof.json")), body_index=dict(path=idx,
            sha256=file_sha256hex(body/idx))), tmp_path, tmp_path/"changed")
    save_file(dict(ngram=ngram+1, weight=x), src / "mixed.safetensors")
    with pytest.raises(ValueError, match="original body source identity differs"):
        body_source(spec, tmp_path, body)


@pytest.mark.parametrize("change", ["none", "rank", "arm", "overlap", "coordinates", "crossed", "wire",
                                    "span_overlap", "span_touch", "span_missing"])
def test_two_rank_campaign_receipt_uses_measured_backings_and_pairs(tmp_path, change):
    from safetensors.torch import save
    from copy import deepcopy
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from tests.pact_v2_fixtures import BF, op_row, receipt_fixture

    def put(name, value):
        return write(tmp_path, name, codec.encoded(value))

    order = ["qkv", "out"]
    scope = receipt_fixture(tmp_path, ranks=2)["scope"] | {"fixed_launches": {"decode": []}}
    topo = put("topology.json",dict(blocks=[dict(module=n) for n in order]))
    plan = put("plan.json",dict(tensor_parallel=2,topology_sha256=topo["sha256"],stacks={}))
    def tokens(name, rows):
        metadata = {}
        if change.startswith("span_"):
            if name == "fit":
                rows = [[17, 18, 19, 20], [25, 26, 27, 28]]
                start = 0
            else:
                rows = [[18, 19], [30, 31]]
                start = 4 if change == "span_touch" else 1
            if name == "fit" or change != "span_missing":
                spans = [dict(corpus="books", document=str(i), start=start, end=start + len(row))
                         for i, row in enumerate(rows)]
                metadata["source_token_spans"] = codec.encoded(spans).decode()
        return write(tmp_path, name, save({"input_ids": torch.tensor(rows)}, metadata=metadata))
    fit = tokens("fit", [[17], [18]])
    gate = tokens("gate", [[18], [17]] if change == "overlap" else [[23], [24]])
    source_files = put("files", {"model.safetensors":"1"*64})
    manifest = put("manifest", {"modules":{}})
    refs = dict(manifest=manifest, census=[], trials=[])
    frames = [{n:{n+".wire_bytes":dict(bytes=40+r+i)} for i,n in enumerate(order)} for r in range(2)]
    refs["export_binding"] = put("export", dict(manifest_sha256=manifest["sha256"],
        source_files_sha256=source_files["sha256"], plan_inputs_sha256=plan["sha256"], rank_frames=frames))
    inputs = dict(source_files_sha256=source_files["sha256"], split="fit", ids_sha256=fit["sha256"],routing_sha256=None,
        plan_inputs_sha256=plan["sha256"],phases={"decode":dict(windows=[0],context_length=1)},reps=8)
    for rank in range(2):
        ops,backings={},[]
        prefix = f"rank{rank}/" if rank else ""
        for n,size in [("qkv",100+rank),("out",121+rank),("norm",8)]:
            key = prefix + (f"{BF}_R1024/{n}" if n != "norm" else "stock")
            if n != "norm":
                ops[key] = op_row(BF,n,[n],[1024],rank=rank) | {"launches":{"decode":["bf16.kernel","resident"]}}
            backings.append(dict(rank=rank,backing=n,byte_count=size,owners=[dict(operator=key,module=n,tensor="weight")]))
        census = dict(arm="uniform",rank=rank,native_extensions={"bf16.so":"6"*64},runtime=dict(packages={"vllm":"fixture"},image_digest=scope["runtime_image_digest"],tp=2,flags={},
            tessera_commit=scope["tessera_commit"],contract_sha256=scope["contract_sha256"],decode_once="0",execution_mode="eager"),
            placement=dict(layout="uniform"),isolated_stream_prime_cycles=2000,measurement=inputs,
            checkpoint_manifest_sha256=manifest["sha256"],resident_cuda_bytes=229+2*rank,
            backings=backings,operators=ops,fixed_modules=["norm"], rank_frames_sha256=codec.sha256(frames[rank]), export_binding_sha256=refs["export_binding"]["sha256"],
            rank_wire_bytes={n:40+i+(1-rank if change=="wire" else rank) for i,n in enumerate(order)})
        refs["census"].append(put(f"c{rank}",census))
        samples = []
        for i in range(8):
            # The two joined draws have a mean residual of 0.625 ms on rank 0 and 0.750 ms on rank 1.
            sample = dict(phase="decode",rep=i,order=order)
            for side,delta in (("A",-0.01),("B",0.01)):
                x = 1.0+i/100
                sample[side] = dict(left=dict(qkv=x),right=dict(out=.875),isolated=dict(qkv=x,out=1.),
                                    joined=dict(out=x+1.5+rank/8+delta),whole=x+1.75+rank/4+delta)
            samples.append(sample)
        if change == "crossed":
            for i, sample in enumerate(samples):
                for side in ("A", "B"):
                    sample[side]["isolated"]["qkv"] = 9 if i % 2 == rank else 1
        refs["trials"].append(put(f"t{rank}",dict(census_sha256=refs["census"][-1]["sha256"], prime_cycles=2000,measurement=inputs,rows=samples)))
    spec = dict(plan_inputs=plan, topology=topo,fit_ids=fit,gate_ids=gate,
                source_files=source_files, scope={"checkpoint_kind":"operator_fixture"},arms=dict(uniform=refs))
    out = tmp_path/"result"
    if change == "rank":
        refs["trials"][0] = refs["trials"][1]
    if change in ("arm", "coordinates"):
        other = deepcopy(refs)
        for r in range(2):
            census = campaign_json((tmp_path/f"c{r}").read_bytes())
            census["arm"] = "second"
            if change == "coordinates":
                census["measurement"]["phases"]["decode"]["windows"] = [1]
            ref = other["census"][r] = put(f"d{r}", census)
            if change == "coordinates":
                trial = campaign_json((tmp_path/f"t{r}").read_bytes())
                other["trials"][r] = put(f"u{r}", trial | dict(census_sha256=ref["sha256"], measurement=census["measurement"]))
        spec["arms"]["second"] = other
    if change in ("rank", "arm", "overlap", "coordinates", "wire", "span_overlap", "span_missing"):
        message = {"rank":"trial census", "arm":"trial census", "overlap":"overlap", "coordinates":"coordinates", "wire":"rank wire",
                   "span_overlap":"source token spans overlap","span_missing":"missing source token spans"}[change]
        with pytest.raises(ValueError, match=message):
            assemble_stage2(spec,tmp_path,out)
        return
    assemble_stage2(spec,tmp_path,out)
    receipt = campaign_json((out/"commingling_penalties.json").read_bytes())
    if change == "crossed":
        binding = receipt["evidence"]["synchronous_isolated"]
        times = campaign_json((out/binding["path"]).read_bytes())
        assert times["uniform"]["decode"]["qkv"] == 9
        return
    assert [row["price"]["admitted_ticks"] for row in receipt["boundary_rows"]] == [750_000]
    assert [row["price"]["admitted_ticks"] for row in receipt["checkpoint_rows"]] == [250_000]
    assert sorted((b["rank"],b["byte_count"]) for b in receipt["resident_inventory"]) == [
        (0,8),(0,100),(0,121),(1,8),(1,101),(1,122)]
    with pytest.raises(ValueError, match="runtime_image_digest differs"):
        assemble_stage2(spec | {"scope": spec["scope"] | {"runtime_image_digest": "sha256:"+"f"*64}},
                        tmp_path, tmp_path/"wrong-image")
    damaged = campaign_json((tmp_path/"t1").read_bytes()) | {"prime_cycles":0}
    refs["trials"][1] = put("unprimed",damaged)
    with pytest.raises(ValueError, match="stream prime"):
        assemble_stage2(spec,tmp_path,tmp_path/"refused")


def test_export_plan_uses_checkpoint_passthrough_and_contract_suffix(tmp_path):
    from prismaquant.pact_campaign import main
    fmt = "TESSERA_E4M3_K1_R832@e4m3_per_row_unfloored_t2"
    entry = dict(grid="E4M3",q256=832,activation_contract="e4m3_per_row_unfloored_t2")
    topology = write(tmp_path,"topology.json",codec.encoded(dict(blocks=[
        dict(module="ple.kv_proj", members=["k","v"],candidate_formats=[[fmt,fmt]])])))
    inputs = dict(passthrough={"model.indexer.weight":"PASSTHROUGH"}, fixed_entries={}, format_entries={fmt:entry},
        source_keys=dict(k="model.ple.key_proj.weight",v="model.ple.value_proj.weight"),stacks={}, shared_files={},
        topology_sha256=topology["sha256"])
    assignment=write(tmp_path,"a.json",codec.encoded(dict(k=fmt,v=fmt)))
    spec=dict(plan_inputs=write(tmp_path,"inputs.json",codec.encoded(inputs)),topology=topology,assignment=assignment)
    write(tmp_path,"spec.json",codec.encoded(spec))
    main(["export-plan",str(tmp_path/"spec.json"),str(tmp_path/"export")])
    assert campaign_json((tmp_path/"export/plan.json").read_bytes()) == {
        "model.ple.key_proj.weight":entry, "model.ple.value_proj.weight":entry, "model.indexer.weight":"PASSTHROUGH"}


def test_tp2_menu_reads_the_pinned_contract():
    from prismaquant.pact_campaign_plan import rank_shape
    shape = (2048,2048)
    fmt = "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2"
    assert rank_shape(fmt,shape,2,"column","dense") == (1024,2048)
    with pytest.raises(ValueError):
        rank_shape(fmt,shape,2,"row","dense")
    with pytest.raises(ValueError):
        rank_shape("TESSERA_BF16_K1_R1024",shape,2,"column","dense")


def test_placement_and_job_specs_run_outside_spec_directory(tmp_path):
    from prismaquant.pact_campaign import main

    dense, a, b = "dense", "moe.0", "moe.1"
    blocks = [{"module": dense, "members": [dense], "candidate_formats": [["a", "D_R832"]]},
              {"module": "moe", "members": [a, b], "candidate_formats": [["b", "D_R1024"]]}]
    topo = write(tmp_path, "topo.json", codec.encoded(dict(blocks=blocks)))
    plan = write(tmp_path, "plan.json", codec.encoded(dict(topology_sha256=topo["sha256"], tensor_parallel=1,
        model=str(tmp_path),shared_files={},fixed_members={}, stacks={"moe": {}}, expert_units={a: {"expert": 0}, b: {"expert": 1}})))
    recipe = dict(topology=topo, arms=dict(endpoint=dict(layout="uniform", pattern=[0], run_length=1)))
    write(tmp_path, "recipe.json", codec.encoded(recipe))
    main(["placements", str(tmp_path/"recipe.json"), str(tmp_path/"placements")])
    assert campaign_json((tmp_path/"placements/endpoint.json").read_bytes()) == {dense:"D_R832", a:"D_R1024", b:"D_R1024"}
    fit = write(tmp_path, "fit", b"draws")
    jobs = dict(stage="wire-shard", image="local/test@sha256:" + "2"*64, experts_per_shard=1,
                measurement=dict(fit_ids=fit), work_dir=str(tmp_path/"run"), topology=topo, plan_inputs=plan)
    write(tmp_path, "jobspec.json", codec.encoded(jobs))
    main(["jobs", str(tmp_path/"jobspec.json"), str(tmp_path/"jobs")])
    descriptors = campaign_json((tmp_path/"jobs/jobs.json").read_bytes())
    actual = []
    for descriptor in descriptors:
        spec_path, output_path = map(Path, descriptor["argv"][-2:])
        assert spec_path.is_file() and output_path.parent == tmp_path/"run"
        job = campaign_json(spec_path.read_bytes())
        assert job["fit_ids"]["path"] == str(tmp_path/"fit")
        actual.append((job["block"], job["start"], job["end"]))
    assert actual == [(dense,0,1), ("moe",0,1), ("moe",1,2)]


def test_native_expert_routes_and_weights_retain_the_input_split():
    from prismaquant.pact_campaign_probe import capture_routes

    class Experts(torch.nn.Module):
        def forward(self, x, ids, weights):
            return x

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Experts()

        def forward(self, input_ids, use_cache):
            ids = input_ids.flatten().unsqueeze(1)
            return self.experts(ids, ids % 3, ids.float() / 8)

    model = Teacher()
    traces = capture_routes(model, {7: model.experts},
                            {"fit": torch.tensor([[2, 3], [4, 5]]), "gate": torch.tensor([[1, 6]])})
    assert traces["fit.layers.7.topk_ids"].tolist() == [[[2], [0]], [[1], [2]]]
    assert traces["gate.layers.7.topk_weights"].tolist() == [[[.125], [.75]]]
    from prismaquant.pact_campaign_receipt import fit_histogram
    assert fit_histogram({"stacks": {"moe": {"layer": 7, "experts": 4}}}, traces, torch.tensor([[2,3],[4,5]])) == {
        "7/0": 1, "7/1": 1, "7/2": 2, "7/3": 0}


def test_teacher_mount_and_split_tensor_contents(tmp_path, monkeypatch):
    import os
    from prismaquant.pact_campaign_offload import bind_teacher_view
    src, shared, active = [tmp_path/k for k in ("src", "shared", "active")]
    for path in (src, shared, active):
        path.mkdir()
    config = b'{"model_type":"fixture"}'
    for path in (src, active):
        (path/"config.json").write_bytes(config)
    table = torch.arange(8, dtype=torch.bfloat16).reshape(4,2)
    body = torch.tensor([8,4], dtype=torch.bfloat16)
    save_file(dict(table=table, body=body), src/"mixed.safetensors")
    shard = shared/"rows.safetensors"
    save_file(dict(table=table), shard)
    os.link(shard, active/shard.name)
    save_file(dict(body=body), active/"body.safetensors")
    for path, mapping in ((src, dict.fromkeys(("body","table"),"mixed.safetensors")),
                          (active, dict(body="body.safetensors",table=shard.name))):
        write(path, "model.safetensors.index.json", codec.encoded(dict(weight_map=mapping)))
    plan = dict(model=str(src),shared_files=dict(weight_map=dict(table=shard.name),
                files={shard.name:dict(source=str(shard),sha256=file_sha256hex(shard))}))
    hashes = {"mixed.safetensors": file_sha256hex(src/"mixed.safetensors")}
    # File identity is exercised here. The writable-mount refusal has its own test.
    monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_flag=os.ST_RDONLY))
    bind_teacher_view(plan,active,hashes)
    save_file(dict(body=body.flip(0)),active/"body.safetensors")
    with pytest.raises(ValueError,match="teacher body differs"):
        bind_teacher_view(plan,active,hashes)


def test_live_cell_requires_the_literal_qualified_image():
    from tessera.serving.contract import cached_serving_contract
    from prismaquant.pact_campaign_prices import launch_agreement

    phase = "decode"
    launch = ("tessera::fused_window_dense", "native_fused_window_dense_bf16")
    record = dict(symbol=launch[0], decoder=launch[1], kind="dense", policy="TESSERA_BF16:resident",
                  shape="M1:N14336:K2048", platform="sm_121", contract="bf16_unquantized", state="served", reason=None)
    op = SimpleNamespace(modules=("gate",), family="TESSERA_BF16_K1", structure="dense",
                         reference_rungs=(1024,), launches={phase:launch}, activation_contract=record["contract"])
    scope = SimpleNamespace(phases={phase:SimpleNamespace(M=1)}, execution_mode="eager")
    contract = cached_serving_contract()
    image = "localhost/prismaquant/spark-vllm-nccl230@sha256:"
    def observed(digest):
        return launch_agreement(contract, scope, op, phase, "TESSERA_BF16_K1_R1024", record,
                                image+digest, measured=True)
    qualified = observed("5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a")
    assert qualified["agreement"]["agrees"] is True and qualified["raw_launch"] == launch
    assert observed("0"*64)["agreement"]["agrees"] is None


def test_fresh_lfm_wave2c_export_plans(tmp_path):
    """The Wave 2C exporter omitted routers that Tessera passes through by default."""
    from prismaquant.pact_campaign_plan import build_campaign_plan, export_plan

    # Keep the complete checkpoint name population with small, shape-valid matrices.
    config = dict(model_type="lfm2_moe", architectures=["Lfm2MoeForCausalLM"], num_hidden_layers=24,
                  num_dense_layers=2, num_experts=32, num_experts_per_tok=4, hidden_size=128, moe_intermediate_size=128)
    write(tmp_path, "config.json", codec.encoded(config))
    names, routers = [], []
    for layer in range(24):
        prefix = f"model.layers.{layer}."
        if layer in (2, 6, 10, 14, 18, 21):
            names.extend(prefix + f"self_attn.{role}_proj.weight" for role in ("q", "k", "v", "out"))
        else:
            names.extend(prefix + f"conv.{role}_proj.weight" for role in ("in", "out"))
        if layer >= 2:
            routers.append(prefix + "feed_forward.gate.weight")
        owners = [f"experts.{i}." for i in range(32)] if layer >= 2 else [""]
        names.extend(prefix + f"feed_forward.{owner}{role}.weight" for owner in owners for role in ("w1", "w3", "w2"))
    save_file({n:torch.zeros(128,128,dtype=torch.uint8) for n in names + routers}, tmp_path/"model.safetensors")
    e2 = "TESSERA_E2M1_K2_R896@e2m1_group16_ue4m3_dynamic_t2"
    e4 = "TESSERA_E4M3_K1_R1088@e4m3_per_row_unfloored_t2"
    pilot = "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2"
    t1 = "TESSERA_E2M1_K2_R896"
    build_campaign_plan(dict(model=".", lane="tessera", tensor_parallel=1,
        candidate_formats=dict(dense=[e4, e2, pilot, t1], routed_moe=[e2, t1])), tmp_path, tmp_path)
    def ref(name):
        return dict(path=name,sha256=file_sha256hex(tmp_path/name))
    topo = campaign_json((tmp_path/"topology.json").read_bytes())
    for dense, routed, expected in (
        (e2, e2, "c8f52a6865b556b32a4367f134dc87cac2564fe807dc178554222ae91cf5b212"),
        (e4, e2, "c5e639ae727f60cd11ed0e9c1c3794f81dbff3e6db0aa68579d6b726513b41bb"),
        (pilot, e2, "f4cd80398b1ed6858dd81f80808c83902a3c6df631761ca612ddebfef79ad44e"),
        (t1, t1, "f5ba4f13a2e662a0bb8d69d0454eb535cea5babe4290222ff6dbcf60a2195e65"),
    ):
        assignment = {u: routed if b['group_name'].endswith('.experts') else dense
                      for b in topo['blocks'] for u in b['members']}
        pin = write(tmp_path, expected+'.json',codec.encoded(assignment))
        export_plan(dict(plan_inputs=ref('plan_inputs.json'),topology=ref('topology.json'),assignment=pin),tmp_path,tmp_path/expected)
        assert file_sha256hex(tmp_path / expected / 'plan.json') == expected


def test_heldout_window_reads_full_teacher_vocabulary(tmp_path):
    from math import log
    from prismaquant.pact_campaign_gold import score_window

    def probe(probabilities):
        logits = torch.tensor(probabilities, dtype=torch.float64).log().expand(3, -1)
        return SimpleNamespace(rank=0, hidden=logits, model=SimpleNamespace(compute_logits=lambda x: x))

    tokens = [0, 1, 0]
    path = tmp_path / "teacher.npy"
    teacher = score_window(probe([0.25, 0.25, 0.5]), tokens, path, None)
    assert teacher["token"] == 2 and teacher["nll"] == pytest.approx(log(4))
    ref = dict(path=str(path), sha256=file_sha256hex(path))
    arm = score_window(probe([0.125, 0.125, 0.75]), tokens, tmp_path/"arm.npy", ref)
    assert arm["nll"] == pytest.approx(log(8))
    assert arm["kl"] == pytest.approx(0.5 * log(2) + 0.5 * log(2 / 3))
    with pytest.raises(ValueError, match="teacher window digest"):
        score_window(probe([0.125, 0.125, 0.75]), tokens, tmp_path/"arm.npy", dict(ref, sha256="0"*64))


def test_deployed_qkvz_keeps_physical_wires_and_prices_the_two_checkpoint_projections():
    from prismaquant.pact_campaign_plan import deployed

    qkv, z = ("model.layers.1.linear_attn.in_proj_" + suffix for suffix in ("qkv", "z"))
    owner = qkv + "z"
    plan = dict(source_keys={k: k + ".weight" for k in (qkv, z)}, expert_units={}, fixed_members={})
    topology = dict(blocks=[dict(module=owner, members=[qkv, z])], fixed_wire_manifest={})
    roles = [
        dict(tensor=k + ".weight", rows=rows, row_offset=offset, source_rows=total,
             cols=2048, padding_rows=0, q256=1024, cached_blob_sha256=seal*64)
        for k, rows, offset, total, seal in ((qkv, 2048, 0, 8192, "a"), (qkv, 2048, 2048, 8192, "b"),
                                            (qkv, 4096, 4096, 8192, "c"), (z, 4096, 0, 4096, "d"))]
    manifest = dict(modules={owner: dict(roles=roles, family="TESSERA_FP8", activation_contract="e4m3_per_row_unfloored_t2")})
    modules, assignment = deployed(plan, topology, manifest)
    assert set(assignment) == {qkv, z}
    assert [r["rows"] for r in modules[owner]["roles"]] == [2048, 2048, 4096, 4096]
    assert [r["rows"] for r in modules[owner]["source_roles"]] == [8192, 4096]
    roles[1]["row_offset"] = 0
    with pytest.raises(ValueError, match="invalid exported dense slices"):
        deployed(plan, topology, manifest)


def test_zero_cotangent_and_exact_render_have_different_evidence():
    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(3, 3, bias=False)
            self.proj.weight = torch.nn.Parameter(torch.eye(3), requires_grad=False)
            self.factor = 1.

        def forward(self, input_ids, use_cache):
            x = torch.nn.functional.one_hot(input_ids, 3).float()
            return SimpleNamespace(logits=self.factor * self.proj(x))

    model = Teacher()
    fmt = "TESSERA_BF16_K1_R1024"
    args = (model, torch.tensor([[0,1],[2,1]]), {"ple":model.proj}, None, None,
            {("ple",fmt):model.proj.weight}, [fmt], {}, 2, 5774)
    assert measure_b2(*args)[0] == {("ple",fmt):0.}
    model.factor = 0.
    with pytest.raises(ValueError, match="nonzero cotangent"):
        measure_b2(*args)


def test_serving_refuses_writable_shared_shard(tmp_path):
    import os
    from prismaquant.pact_campaign_offload import bind_shared_view
    original = tmp_path/"original"
    original.write_bytes(b"rows")
    os.link(original, tmp_path/"shard")
    shared = dict(files={"shard":dict(sha256=file_sha256hex(original), source=str(original))}, weight_map={"table":"shard"})
    with pytest.raises(ValueError, match="read-only"):
        bind_shared_view(shared, tmp_path, shared["weight_map"])


def test_teacher_logits_consume_authenticated_snapshot(tmp_path, monkeypatch):
    import numpy as np
    from prismaquant.pact_campaign_gold import score_window

    hidden = torch.tensor([[3., 1.], [4., 2.], [0., 1.]])
    path = tmp_path/"gold.npy"
    original = hidden[:-1].double().log_softmax(-1).numpy()
    np.save(path, original)
    pin = dict(path=str(path), sha256=file_sha256hex(path))
    def switch(reader):
        def read(*args, **kwargs):
            assert Path(args[0]).parent.parent == tmp_path
            np.save(path, original[:, ::-1])
            return reader(*args, **kwargs)
        return read
    monkeypatch.setattr(np, "load", switch(np.load))
    model = SimpleNamespace(compute_logits=lambda x:x)
    result = score_window(SimpleNamespace(rank=0, hidden=hidden, model=model), [0,1,0], tmp_path/"arm.npy", pin)
    assert result["kl"] == pytest.approx(0., abs=1e-14)


def test_local_census_geometry_includes_each_rank_role():
    from prismaquant.pact_campaign_plan import local_geometry
    dense = dict(member_order=["q","k"], source_roles=[dict(rows=1024,cols=512),dict(rows=256,cols=512)])
    assert local_geometry(dense, {"q":[512,512], "k":[128,512]}) == ([512,128], (640,512))
    assert local_geometry(dense, {"q":[1024,256], "k":[256,256]}) == ([1024,256], (1280,256))


def test_packed_cotangent_is_checked_after_splitting():
    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up = torch.nn.Parameter(torch.eye(3).repeat(2,1).unsqueeze(0), requires_grad=False)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            gate, up = torch.nn.functional.linear(hidden_states, self.gate_up[0]).chunk(2,-1)
            return gate + 0*up

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Experts()

        def forward(self,input_ids,use_cache):
            return SimpleNamespace(logits=self.experts(torch.nn.functional.one_hot(input_ids,3).float(),ids,weights))

    model = Teacher()
    ids, weights = torch.zeros(2,1,dtype=torch.long), torch.ones(2,1)
    fmt = "TESSERA_BF16_K1_R1024"
    with pytest.raises(ValueError, match="nonzero cotangent.*up"):
        measure_b2(model, torch.tensor([[0,1]]), {}, (model.experts, {"gate_up":{0:("gate","up")}}),
                   lambda _: (ids,weights), {(n,fmt):torch.eye(3) for n in ("gate","up")}, [fmt], {}, 2, 5774)


def test_selector_reopening_comparison_row_refuses_before_publication(tmp_path):
    from prismaquant.select_validated_frontier import main
    source = tmp_path/"reference.json"
    source.write_text('{"q":"TESSERA_E4M3_K1_R1088","moe":"TESSERA_E4M3_K1_R896"}')
    from prismaquant.footprint import assignment_serialization_sha256
    digest = assignment_serialization_sha256(campaign_json(source.read_bytes()))
    validation=write(tmp_path,"validation",codec.encoded({"results":[dict(label="reference",path=str(source),
        assignment_sha256=digest,bpp=4.0,kl=.1,comparison_only=True)]}))
    with pytest.raises(ValueError, match="mixed reference"):
        main(["--validation-json",str(tmp_path/validation["path"]),"--mode","best-kl",
              "--output-layer-config",str(tmp_path/"selected"),"--output-assignment",str(tmp_path/"assignment"),
              "--output-summary",str(tmp_path/"summary")])
    assert not (tmp_path/"selected").exists()


def test_served_index_pins_metadata_and_tensor_mapping(tmp_path):
    from prismaquant.pact_campaign_offload import bind_export
    file = tmp_path/"body.safetensors"
    save_file({"head":torch.tensor([7,11])},file)
    index = tmp_path/"model.safetensors.index.json"
    mapping = {"head":file.name}
    index.write_bytes(codec.encoded({"weight_map":mapping, "metadata":{"total_size":16}}))
    cfg = write(tmp_path,"config.json",b"{}")
    binding = dict(tensors=mapping, files={file.name:file_sha256hex(file)}, config_sha256=cfg["sha256"],
                   index_sha256=file_sha256hex(index))
    bind_export(tmp_path, {"shared_files":{}, "tensor_parallel":1}, binding)
    index.write_bytes(codec.encoded({"weight_map":mapping, "metadata":{"total_size":17}}))
    with pytest.raises(ValueError, match="served body"):
        bind_export(tmp_path, {"shared_files":{}, "tensor_parallel":1}, binding)


@pytest.mark.parametrize("eta", [True, False, -1, "inf", "nan", float("1e999")])
def test_campaign_rejects_invalid_eta_before_reading_inputs(tmp_path, eta):
    from prismaquant.pact_campaign_select import select
    with pytest.raises(ValueError, match="tail.eta"):
        select({"tail_eta":eta}, tmp_path, tmp_path)


def test_rank_frames_bind_the_mounted_wire_and_role_order(tmp_path):
    from copy import deepcopy
    from tessera.export import encode_linear_planes
    from tessera.fused_frame import pack_fused
    from prismaquant.digests import bytes_sha256hex
    from prismaquant.pact_campaign_wire import producer_rank_frames
    from prismaquant.pact_campaign_offload import bind_export
    from prismaquant.tessera_formats import get_tessera_family

    module = "linear"
    key = module + ".wire_bytes"
    roles, wires = [], []
    grid = get_tessera_family("TESSERA_E4M3_K1").payload_grid()
    weights = torch.randn((2, 32, 256), generator=torch.Generator().manual_seed(5774))
    for role, weight in zip(("q", "k"), weights, strict=True):
        blob = encode_linear_planes(weight, grid=grid, q256=1024, name=role, scale_refit=1)[0].blob
        roles.append(dict(tensor=role, role=role, rows=32, cols=256, cached_blob_sha256=bytes_sha256hex(blob)))
        wires.append((role, 32, blob))
    file = tmp_path/"model.safetensors"
    save_file({key:torch.frombuffer(bytearray(pack_fused(wires)),dtype=torch.uint8)}, file)
    config = write(tmp_path, "config.json", b"{}")
    plan = dict(shared_files={}, tensor_parallel=2, rank_shapes={"q":[16,256], "k":[16,256]})
    modules = {module:dict(source_roles=roles, member_order=["q","k"], source_module=module, roles=roles)}
    frames = producer_rank_frames(plan, modules, tmp_path)
    binding = dict(tensors={key:file.name}, index_sha256=None, config_sha256=config["sha256"],
                   files={file.name:file_sha256hex(file)}, rank_frames=frames)
    assert frames[0][module][key]["sha256"] != frames[1][module][key]["sha256"]
    assert bind_export(tmp_path, plan, binding, modules=modules) == frames
    forged = deepcopy(binding)
    forged["rank_frames"][0][module][key]["roles"].reverse()
    with pytest.raises(ValueError, match="served rank frames"):
        bind_export(tmp_path, plan, forged, modules=modules)


@pytest.mark.parametrize("loader", ["pt","auto"])
def test_serving_only_opens_authenticated_safetensors(loader):
    from prismaquant.pact_campaign_serve import serving_options
    plan = dict(shared_files={}, tensor_parallel=1)
    with pytest.raises(ValueError, match="safetensors"):
        serving_options(plan, dict(checkpoint="/weights", engine_options=dict(load_format=loader)))
    assert serving_options(plan, dict(checkpoint="/weights"))["load_format"] == "safetensors"


def test_export_refuses_an_unindexed_safetensor(tmp_path):
    from prismaquant.pact_campaign_offload import bind_export
    shard = tmp_path/"model.safetensors"
    save_file({"head":torch.ones(2)},shard)
    mapping = {"head":shard.name}
    config = write(tmp_path,"config.json",b"{}")
    index = write(tmp_path,"model.safetensors.index.json",codec.encoded({"weight_map":mapping}))
    binding = dict(tensors=mapping, files={shard.name:file_sha256hex(shard)}, config_sha256=config["sha256"],
                   index_sha256=index["sha256"])
    save_file({"hidden":torch.zeros(2)},tmp_path/"extra.safetensors")
    with pytest.raises(ValueError, match="inventory"):
        bind_export(tmp_path,dict(tensor_parallel=1,shared_files={}),binding)


def test_held_out_layout_comes_from_assignment(tmp_path):
    from prismaquant.pact_campaign_jobs import plan_placements
    blocks = [dict(module=n,members=[n],candidate_formats=[[f,f] for f in ("A_R8","B_R8")]) for n in "abcdefgh"]
    topo = write(tmp_path,"topology.json",codec.encoded({"blocks":blocks}))
    arms = {k:dict(pattern=[0,1],run_length=2,layout=k) for k in ("blocked","alternating")}
    with pytest.raises(ValueError, match="layout|duplicate"):
        plan_placements(dict(topology=topo,arms=arms),tmp_path,tmp_path/"out")


def test_stage4_plan_precedes_model_load(tmp_path):
    from prismaquant.pact_campaign_gold import stage4_scope
    from tests.pact_v2_fixtures import BF, op_row, receipt_fixture
    scope = receipt_fixture(tmp_path)["scope"]
    scope["operators"] = {"q":op_row(BF,"q",["q"],[1024])}
    spec = dict(scope=write(tmp_path, "measured.json", codec.encoded(scope)),plan_inputs={"sha256":"f"*64})
    with pytest.raises(ValueError, match="plan differs"):
        stage4_scope(spec,tmp_path)


def test_workload_checks_batch_context_and_all_ranks():
    from prismaquant.pact_campaign_gold import run_workload
    phase = "M4"
    scope = SimpleNamespace(phases={phase:SimpleNamespace(M=4,batch_size=2,context_length=2)},
        operators={"op":SimpleNamespace(launches={phase:("kernel","native")},activation_contract="BF16")})
    labels = [{"module":"op"}]*2
    check = {"op":{phase:dict(agreement=dict(agrees=True),problems=[],platform="chip")}}
    windows = [[10,11,12,13],[20,21,22,23]]
    coords = {phase:dict(windows=[1,0],context_length=2)}
    record = dict(symbol="kernel",decoder="native",platform="chip",contract="BF16")
    def forward(prompts, **kwargs):
        assert prompts == [[20,21],[10,11]]
        return [dict(rank=i, records={"module":record}) for i in range(2)], None
    assert run_workload([phase],coords,windows,scope,labels,check,forward)[0] == {phase:[["module"],["module"]]}
    with pytest.raises(ValueError, match="coordinates"):
        run_workload([phase], {phase:dict(windows=[0],context_length=4)}, windows,scope,labels,check,forward)
    with pytest.raises(ValueError, match="incomplete workload dispatch"):
        run_workload([phase],coords,windows,scope,labels,check,
            lambda *a,**k: ([dict(rank=0,records={"module":record}),dict(rank=1,records={})],None))


def test_static_cost_uses_the_served_scale_and_calibration():
    from prismaquant.pact_campaign_prices import bind_static_costs
    fmt = "TESSERA_E2M1_K2_R896"
    info = dict(format=fmt,contract="e2m1_group16_ue4m3_static",input_global_scale=2.0)
    scales = {"sha256":"a"*64}
    entry = dict(b2=0.125,input_global_scale=2.,input_scales_sha256=scales["sha256"])
    bind_static_costs(info, ["up"], {"up":{fmt:entry}}, scales)
    for change in ({"input_global_scale":1.}, {"input_scales_sha256":"b"*64}):
        with pytest.raises(ValueError,match="B2 activation scale"):
            bind_static_costs(info, ["up"], {"up":{fmt:entry|change}}, scales)


def test_solver_and_native_capture_specs_require_the_sparks(tmp_path):
    from prismaquant.pact_campaign_jobs import jobs
    source = tmp_path/"source"
    source.mkdir()
    evidence = write(tmp_path,"input.json",b"{}")
    topo = write(tmp_path,"topology.json",codec.encoded({"blocks":[]}))
    plan = write(tmp_path,"plan.json",codec.encoded(dict(model=str(source),shared_files={},
                tensor_parallel=1,topology_sha256=topo["sha256"])))
    for stage, inputs in [("solve", {"receipt":evidence,"scope":evidence,"schedule":evidence,"cases":{}}),
                          ("capture-routes", {"fit_ids":evidence,"gate_ids":evidence})]:
        out = tmp_path/stage
        spec = dict(stage=stage,measurement=inputs,work_dir=str(tmp_path/"work"),plan_inputs=plan,topology=topo,
                    image="local/fixture@sha256:"+"a"*64)
        jobs(spec,tmp_path,out,out)
        row, = campaign_json((out/"jobs.json").read_bytes())
        assert row["placement"] == "aarch64"
        assert row["flux_submit_args"] == ["--requires=aarch64"]
        assert row["allowed_hosts"] == ["sparky","sparklina"] and "#5489" in row["placement_reason"]
        assert row["argv"][3:5] == [stage,str(out/f"{stage}.json")]
        if stage == "solve":
            assert row["gpus"] == 0


@pytest.mark.parametrize("stage", ["solve", "replay", "stage1", "stage2"])
def test_campaign_refuses_dl380_measurement_before_opening_inputs(tmp_path, monkeypatch, capsys, stage):
    from prismaquant.pact_campaign import main
    monkeypatch.setattr("socket.gethostname", lambda: "dl380g10")
    with pytest.raises(SystemExit) as exc:
        main([stage, str(tmp_path/"unopened"), str(tmp_path/"out")])
    assert exc.value.code == 2 and "#5489" in capsys.readouterr().err
    assert not (tmp_path/"out").exists()
