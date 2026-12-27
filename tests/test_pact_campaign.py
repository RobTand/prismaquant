import json
import os
import re
import struct
import subprocess
from collections import Counter
from contextlib import contextmanager, nullcontext
import sys
from copy import deepcopy
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.activation_operators import require_full_activation_k
from prismaquant.commingling_receipt import ComminglingScope
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign import main as campaign_main
from prismaquant.pact_campaign_gold import run_workload, score_window
from prismaquant.pact_campaign_io import campaign_json, captured_trace, read_pin, write
from prismaquant.rust_engines import DEFAULT_MANIFESTS_PATH
from prismaquant.pact_campaign_jobs import jobs, shard_rows
from prismaquant.pact_campaign_offload import arm_view, bind_export, body_source, body_view
from prismaquant.pact_campaign_plan import build_campaign_plan, export_plan, shared_files
from prismaquant.pact_campaign_prices import cost_table
from prismaquant.pact_campaign_probe import source_activation_scales
from tests.pact_campaign_checkout import campaign_checkout, put  # noqa: F401
from tests.full_model_b2 import full_model_windows, measure_full_model
from prismaquant.pact_campaign_select import select, verify_workload_dispatch
from tests.pact_v2_fixtures import QWEN4_ARCH, QWEN4_IMAGE
from tests.pact_v2_fixtures import BF, FP4, FP8, op_row, receipt_fixture
from tools.pact_runtime_live import LiveProbe, TraceIndex


GLM_IMAGE = ("localhost/prismaquant/spark-vllm-nccl230@sha256:"
             "5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a")
LFM_IMAGE = ("localhost/prismaquant/spark-vllm-nccl230@sha256:"
             "f8dbe1a02e33ccb7416ab40b72a83e8c725dcb6fed3e90bae4a658cce5e1b7f5")
QWEN3_IMAGE = ("vllm/vllm-openai@sha256:"
               "61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14")
GLM_ARCH = "Glm5NextForConditionalGeneration"
STATIC_NVFP4 = "PQ_FP4_R896"
EMB, EMB_RT, MTP = "model.language_model.embed_tokens", "language_model.model.embed_tokens", "mtp.layers.0.self_attn.o_proj"
SIDECAR_FORMATS = {EMB: STATIC_NVFP4, MTP: FP8 + "_R1024"}
EMB_SHAPE, EMB_ENTRY = (96, 64), {"grid": "E2M1x2", "q256": 896}
QWEN4_PLAN_IMAGE = QWEN4_IMAGE.rpartition("@")[0] + "@sha256:8bcb14650818f5daccea56b97d8d25193f1d7ecd2d4acbd3b79fb9be39ae5799"


NO_SIDECARS = SimpleNamespace(frames={}, modules={}, bytes={}, digests={}, identities={}, prices={})


@pytest.mark.parametrize("architectures", [None, [], "Qwen3ForCausalLM", [" "], [False]])
def test_current_plan_requires_architecture_names(architectures):
    from prismaquant.pact_campaign_io import require_plan_serving_image

    with pytest.raises(ValueError, match="requires a non-empty architectures list"):
        require_plan_serving_image(dict(lane="pqx", architectures=architectures,
                                        environment=dict(serving=dict(image=QWEN3_IMAGE))), QWEN3_IMAGE)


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
    fmt = "PQ_BF16_R1024"
    fit = torch.tensor([[0, 1], [1, 2]])
    renders = {("ple", fmt): torch.zeros(3, 3)}
    disconnect = False
    values, seen = measure_full_model(model, fit, {"ple": model.ple}, None, None, renders, (fmt,), {}, 2, 5774)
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
        measure_full_model(model, fit, {"ple": model.ple}, None, None, renders, (fmt,), {}, 2, 5774)


def file_pin(path, *, base=None):
    return dict(path=str(path if base is None else path.relative_to(base)), sha256=file_sha256hex(path))


@pytest.mark.parametrize("kind", ["teacher", "uniform"])
def test_on_policy_gold_mounts_source_checkpoint_and_manifests(tmp_path, campaign_checkout, put, kind):
    model = tmp_path / "model"
    checkpoint = model if kind == "teacher" else tmp_path / "export"
    checkpoint.mkdir(exist_ok=True)
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH]))
    topo = put("topo", {"blocks": []})
    plan = put("plan", dict(model=str(model), topology_sha256=topo["sha256"], tensor_parallel=1,
                            shared_files={}, architectures=[QWEN4_ARCH], config_sha256=config["sha256"]))
    traces = {key: put(key + "/manifest.json", {"split": key}) for key in ("fit_trace", "gate_trace")}
    request = dict(stage="stage4", image=QWEN4_IMAGE, plan_inputs=plan, topology=topo, measurement=traces,
                   work_dir=str(tmp_path / "work"), arms={"arm": dict(kind=kind, checkpoint=str(checkpoint))})
    out = tmp_path / "jobs"
    jobs(request, tmp_path, out, out)
    row, = campaign_json((out / "jobs.json").read_bytes())
    payload = read_pin(out, row["spec"])
    mounts = campaign_json(row["argv"][4].encode())["container"]["mounts"]
    accessible = {Path(m["source"]) for m in mounts if m["readonly"] and m["source"] == m["target"]}
    assert {model, checkpoint, tmp_path / "fit_trace", tmp_path / "gate_trace"} <= accessible
    assert all(read_pin(out, payload[key]) == {"split": key} for key in traces)
    del traces["gate_trace"]
    with pytest.raises(ValueError, match="gate_trace"):
        jobs(request, tmp_path, out, out)


@pytest.mark.parametrize("tp,ep", [(1, 2), (2, 1)])
def test_distributed_job_matches_container_network_contract(tmp_path, campaign_checkout, put, monkeypatch, tp, ep):
    """One CPU, 8 MiB. Feed the generated serving job to the container adapter."""
    from tests.container_admission import ADMISSION
    from prismaquant.pact_campaign_container import podman_command

    model = tmp_path / "model"
    put("model/config.json", {})
    topo = put("topo", dict(blocks=[]))
    plan = dict(model=str(model), topology_sha256=topo["sha256"], tensor_parallel=tp, expert_parallel=ep,
                stacks={"router": {}} if ep > 1 else {}, shared_files={}, architectures=[QWEN4_ARCH])
    spec = dict(stage="stage4", image=QWEN4_IMAGE, plan_inputs=put("ep", plan), topology=topo, measurement={},
                work_dir=str(tmp_path / "work"), arms=dict(gold=dict(kind="teacher", checkpoint=str(model))))
    config = dict(ep_size=ep, nodes=2, hosts=["worker-b", "worker-a"], master_addr="worker-b", master_port=31234,
                  rank=1, world_size=2, local_rank=0, env=dict(NCCL_IB_DISABLE="0"))
    monkeypatch.setattr("socket.gethostname", lambda: "worker-a.cluster")
    cwd, commit = campaign_checkout
    admitted = ADMISSION | dict(source=dict(checkout=str(cwd), commit=commit), gpus=1, hosts=tuple(config["hosts"]))
    env = dict(FLUX_JOB_NNODES="2", FLUX_TASK_RANK="1", FLUX_TASK_LOCAL_ID="0", CUDA_VISIBLE_DEVICES="0",
               NCCL_SOCKET_IFNAME="ambient")
    out = tmp_path / "jobs"
    jobs(spec, tmp_path, out, out, distributed=config)
    row, = campaign_json((out / "jobs.json").read_bytes())
    argv = row["argv"]
    command = podman_command(campaign_json(argv[4].encode()), argv[6:], cwd=str(cwd), image_id="sha256:" + "a"*64,
                             admission=admitted, cidfile=tmp_path / "cid", environ=env)
    assert {"--network=host", "RANK=1", "WORLD_SIZE=2", "LOCAL_RANK=0", "MASTER_ADDR=worker-b",
            "MASTER_PORT=31234", "NCCL_IB_DISABLE=0"} <= set(command)
    assert all("NCCL_SOCKET_IFNAME" not in arg for arg in command)
    if ep > 1:
        with pytest.raises(ValueError, match="routed stack"):
            jobs(dict(spec, plan_inputs=put("dense", dict(plan, stacks={}))), tmp_path, out, out, distributed=config)
    else:
        local = tmp_path / "local"
        jobs(spec, tmp_path, local, local)
        row, = campaign_json((local / "jobs.json").read_bytes())
        assert (row["hosts"], row["tensor_parallel"]) == (1, 2) and "distributed" not in json.loads(row["argv"][4])
    single = put("single", plan | dict(tensor_parallel=1, expert_parallel=1))
    for change, invalid in ((dict(stage="capture-routes"), config), (dict(plan_inputs=single), config),
                            ({}, config | dict(nodes=1)), ({}, config | dict(ep_size=3-ep)), ({}, config | dict(world_size=4))):
        with pytest.raises(ValueError, match="distributed"):
            jobs(spec | change, tmp_path, out, out, distributed=invalid)


def test_host_export_binds_the_serving_image_without_its_launcher(tmp_path, monkeypatch):
    from prismaquant.pact_campaign_io import SPARK_STAGES, measured_environment

    image = QWEN4_IMAGE
    pins = dict(serving=dict(image=image, packages={"no-such-package": "1"}))
    plan, spec = dict(environment=pins), dict(image=image, environment=pins)
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    measured_environment(plan, spec, "serving", launcher=False)
    for changed, launcher in ((dict(spec, image="other@sha256:" + "0"*64), False), (spec, True)):
        with pytest.raises(ValueError, match="launcher image differs"):
            measured_environment(plan, changed, "serving", launcher=launcher)
    monkeypatch.setenv("PACT_IMAGE_DIGEST", image.rpartition("@")[2])
    with pytest.raises(Exception, match="no-such-package"):
        measured_environment(plan, spec, "serving")
    assert "export-arm" not in SPARK_STAGES


def test_vllm_apply_model_serialization_restores_previous_env_on_error(monkeypatch):
    from tools import pact_runtime_measure as measure

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "0")
    with pytest.raises(RuntimeError, match="boom"):
        with measure._vllm_apply_model_serialization():
            assert os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION") == "1"
            raise RuntimeError("boom")
    assert os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION") == "0"


def test_offload_validates_native_scale_in_a_separate_shard(tmp_path):
    weight, scale = "layers.14.lookup.weight", "layers.14.lookup.scale"
    mapping = {weight: "47.safetensors", scale: "48.safetensors"}
    save_file({weight: torch.ones(2, 256).to(torch.float8_e4m3fn)}, tmp_path / mapping[weight])
    path = tmp_path / mapping[scale]
    save_file({scale: torch.full((2, 8), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)}, path)
    hashes = {name: file_sha256hex(tmp_path / name) for name in mapping.values()}
    spec = dict(index=write(tmp_path, "index", codec.encoded(dict(weight_map=mapping))),
                sha256sums=write(tmp_path, "sums", codec.encoded(hashes)))
    expected = {weight: dict(shape=[2, 256], dtype="F8_E4M3"), scale: dict(shape=[2, 8], dtype="F8_E8M0")}
    names, files = shared_files(spec, tmp_path, expected)
    assert names == mapping and {k: v["sha256"] for k, v in files.items()} == hashes
    save_file({scale: torch.zeros(2, 8, dtype=torch.uint8)}, path)
    with pytest.raises(ValueError, match="wrong shared shard roster"):
        shared_files(spec, tmp_path, expected)


def test_offload_split_source_and_arm_view(tmp_path, campaign_checkout):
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
    os.link(src/"config.json",body/"config.json")
    idx = "model.safetensors.index.json"
    body_index = campaign_json((body / idx).read_bytes())
    assert body_index == dict(metadata=dict(total_size=4), weight_map=dict(weight="mixed.safetensors"))
    view_spec = dict(spec, body=str(body), shared_proof=file_pin(body/"shared_proof.json"),
                     body_index=file_pin(body/idx, base=body))
    arm_view(view_spec, tmp_path, view)
    assert campaign_json((view / idx).read_bytes()) == dict(metadata=dict(total_size=28),
        weight_map=dict(weight="mixed.safetensors",ngram="rows.safetensors"))
    assert Path(campaign_json((view / "mounts.json").read_bytes())[shard.name]["source"]).samefile(shard)
    rows = shard.read_bytes()
    shard.write_bytes(rows[:-1] + bytes([rows[-1] ^ 1]))
    arm_view(view_spec, tmp_path, tmp_path/"same-size")
    shard.write_bytes(rows[:-1])
    with pytest.raises(ValueError, match="size"):
        arm_view(view_spec, tmp_path, tmp_path/"truncated")
    shard.write_bytes(rows)
    assert read_pin(tmp_path, view_spec["shared_proof"])["files"] == {
        "mixed.safetensors": file_sha256hex(body / "mixed.safetensors")}
    block = dict(module="weight", members=["weight"], candidate_formats=[[BF + "_R1024", BF + "_R1024"]])
    topo = write(tmp_path, "inputs/topology.json", codec.encoded({"blocks": [block]}))
    job_plan = write(tmp_path, "inputs/job-plan.json", codec.encoded(plan | dict(
        tensor_parallel=1, topology_sha256=topo["sha256"], architectures=["Qwen4MoeForConditionalGeneration"])))
    request = dict(stage="stage2", plan_inputs=job_plan, topology=topo, work_dir=str(tmp_path/"work"),
        measurement={"checkpoint_mounts":file_pin(view/"mounts.json")}, image=QWEN4_IMAGE,
        arms={"baseline": dict(checkpoint="/checkpoint", placement={"layout": "uniform"},
                               assignment=write(tmp_path, "inputs/assignment.json", codec.encoded({"weight": BF + "_R1024"})))})
    jobs(request, tmp_path, tmp_path/"jobs", tmp_path/"jobs")
    job, = campaign_json((tmp_path/"jobs/jobs.json").read_bytes())
    assert job["name"] == "stage2-baseline" and job["argv"][-1] == str(tmp_path/"work/stage2-baseline")
    launch = campaign_json(job["argv"][4].encode())
    assert launch["env"]["PACT_LANE"] == "pqx"
    assert launch["env"]["PYTHONPATH"] == "/workspace"
    mounts = {m["target"]: (m["source"], m["readonly"]) for m in launch["container"]["mounts"]}
    for name, path in [(idx,view/idx), ("config.json",body/"config.json"),
                       ("mixed.safetensors",body/"mixed.safetensors"), (shard.name,shard)]:
        assert mounts["/checkpoint/"+name] == (str(path), True)
    assert mounts[str(src/"config.json")] == (str(src/"config.json"), True)
    assert mounts[str(shared)] == (str(shared), True)
    assert mounts["/run/prismaquant/flux-hostname"] == ("/etc/hostname", True)
    assert all(any(Path(crate["path"]).is_relative_to(target) and source == target and readonly
                   for target, (source, readonly) in mounts.items())  # a Spark container sees every aarch64 engine
               for crate in campaign_json(DEFAULT_MANIFESTS_PATH.read_bytes())["architectures"]["aarch64"]["crates"].values())
    for target in ("relative", "/safe/../usr", "/workspace", "/run/prismaquant/view", "/opt", "/bad,target",
                   src / "unused", body, shared, view, tmp_path / "work/subdir", tmp_path / "jobs"):
        request["arms"]["baseline"]["checkpoint"] = str(target)
        with pytest.raises(ValueError, match="checkpoint mount target"):
            jobs(request, tmp_path, tmp_path/"jobs", tmp_path/"jobs")
    env = dict(capture=dict(image="capture@sha256:"+"d"*64), serving=dict(image=None))
    hplan = write(tmp_path, "capture-plan.json", codec.encoded(plan | dict(environment=env, architectures=[], topology_sha256=topo["sha256"])))
    digest_cache, work = tmp_path/"digests", tmp_path/"work"
    jobs(dict(stage="capture-hessians", plan_inputs=hplan, topology=topo, work_dir=str(work),
              measurement=dict(source_digest_cache=str(digest_cache))), tmp_path, tmp_path/"hj", tmp_path/"hj")
    row, = campaign_json((tmp_path/"hj/jobs.json").read_bytes())
    launch = campaign_json(row["argv"][4].encode())["container"]
    assert row["name"] == "capture-hessians" and row["tensor_parallel"] == 1 and launch["image"] == env["capture"]["image"]
    mounts = {m["target"]: (m["source"], m["readonly"]) for m in launch["mounts"]}
    for path in (src, shared, digest_cache, work):
        assert mounts[str(path)] == (str(path), path in (src, shared))
    assert all(any(Path(crate["path"]).is_relative_to(target) and source == target and readonly
                   for target, (source, readonly) in mounts.items())  # a Spark container sees every aarch64 engine
               for crate in campaign_json(DEFAULT_MANIFESTS_PATH.read_bytes())["architectures"]["aarch64"]["crates"].values())
    env["serving"]["image"] = GLM_IMAGE
    pins = write(tmp_path, "pins.json", codec.encoded(env))
    serving = dict(stage="stage2", plan_inputs=hplan, topology=topo, work_dir=str(work), environment=pins)
    with pytest.raises(ValueError, match="requires a non-empty architectures list"):
        jobs(serving, tmp_path, work, work)
    serving_plan = dict(read_pin(tmp_path, hplan), architectures=[QWEN4_ARCH])
    serving["plan_inputs"] = write(tmp_path, "serving-plan.json", codec.encoded(serving_plan))
    with pytest.raises(ValueError, match="serving image differs from the construction census"):
        jobs(serving, tmp_path, work, work)
    save_file(dict(weight=x.view(torch.float16)), body/"mixed.safetensors")
    with pytest.raises(ValueError, match="layout"):
        arm_view(view_spec, tmp_path, tmp_path/"changed")
    save_file(dict(ngram=ngram.T.contiguous(), weight=x), src / "mixed.safetensors")
    with pytest.raises(ValueError, match="shared table layout"):
        body_source(spec, tmp_path, body)


def test_release_requires_a_verified_pool_and_allocation(tmp_path):
    with pytest.raises(ValueError, match="verified pool and a physical allocation"):
        export_plan({}, tmp_path, tmp_path / "export")
    assert not (tmp_path / "export").exists()


@pytest.mark.parametrize("field,value", [("scale_refit", 3), ("scale_grid", "po2"), ("scale_group_k", 32)])
def test_stage_zero_refuses_producer_options(tmp_path, field, value):
    from prismaquant.pact_campaign_plan import campaign_plan_documents

    config = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], num_hidden_layers=1)
    write(tmp_path, "config.json", codec.encoded(config))
    spec = dict(model=".", tensor_parallel=1, candidate_formats={"dense": ["BF16"]})
    with pytest.raises(ValueError, match="unsupported PQX options.*" + field):
        campaign_plan_documents(spec | {field: value}, tmp_path)


@pytest.mark.parametrize("key,value,override", [
    ("scale_refit", 3, 4), ("scale_grid", "po2", "ue4m3"), ("scale_group_k", 32, 16),
    ("scale_group_k", 128, 256), ("scale_group_k", 256, 128),
])
def test_wire_request_can_only_echo_the_planned_scale_policy(key, value, override):
    from prismaquant.pact_campaign_plan import wire_scale_policy

    planned = {key: value}
    assert wire_scale_policy(planned, {}) == planned
    assert wire_scale_policy(planned, {}, planned) == planned
    for plan, request in [({}, planned), ({}, {key: None}), (planned, {key: override}), (planned, {key: None})]:
        with pytest.raises(ValueError, match=f"{key} differs from plan_inputs"):
            wire_scale_policy(plan, {}, request)


@pytest.mark.parametrize("fixed", [True, False])
def test_tied_main_head_leaves_independent_decoder_linear(tmp_path, fixed):
    config = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], num_hidden_layers=1,
                  hidden_size=2048, vocab_size=512, tie_word_embeddings=True)
    write(tmp_path, "config.json", codec.encoded(config))
    aux = "model.layers.0.self_attn.o_proj"
    body = "model.layers.0.mlp.down_proj"
    tensors = {n + ".weight": torch.zeros(256, 2048, dtype=torch.bfloat16) for n in (body, aux)}
    save_file(tensors, tmp_path / "model.safetensors")
    spec = dict(model=".", tensor_parallel=1, candidate_formats={"dense": ["EXL3_K4"]},
                fixed_bf16=[aux + ".weight"] if fixed else [])
    build_campaign_plan(spec, tmp_path, tmp_path)
    plan = campaign_json((tmp_path / "plan_inputs.json").read_bytes())
    assert plan["lane"] == "pqx"
    assert plan["source_keys"] == {n: n + ".weight" for n in ([body] if fixed else [aux, body])}
    assert plan["quantizable_params"] == (524_288 if fixed else 1_048_576)
    if fixed:
        assert plan["fixed_source_bytes"][aux + ".weight"] == 1_048_576


@pytest.mark.parametrize("field", ["topology", "plan_inputs", "source_files", "fit_ids", "gate_ids", "image", "routing_traces"])
def test_capture_receipt_binds_each_identity(tmp_path, field):
    keys = ("plan_inputs", "topology", "source_files", "fit_ids", "gate_ids")
    pins = {k: write(tmp_path, k, k.encode()) for k in keys}
    image = "capture@sha256:"+"a"*64
    trace = write(tmp_path, "trace", b"observed expert IDs")
    capture = dict(inputs=dict(pins, image=image), routing_traces=trace)
    if field == "image":
        capture["inputs"][field] = "capture@sha256:"+"b"*64
    elif field == "routing_traces":
        capture[field] = pins["fit_ids"]
    else:
        capture["inputs"][field] = trace
    spec = dict(pins, routing_traces=trace, route_capture=write(tmp_path, "routes.json", codec.encoded(capture)))
    with pytest.raises(ValueError, match="route capture has different"):
        captured_trace({"environment":{"capture":{"image":image}}}, spec, tmp_path)


@pytest.fixture
def replanned_routes(tmp_path, put):
    fmt = BF + "_R1024"
    block = dict(module="moe", members=["gate", "up"], layer_index=0, candidate_formats=[[fmt, fmt]])
    old = put("receipt/plan/topology", dict(blocks=[dict(block, candidate_formats=[[fmt, fmt], ["BF16", "BF16"]])]))
    env = dict(capture=dict(image=GLM_IMAGE, packages={"torch": "2"}), serving=dict(image=QWEN4_PLAN_IMAGE))
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH]))
    plan = dict(model=str(tmp_path / "model"), profile="qwen4", architectures=[QWEN4_ARCH], model_type="qwen4_moe",
                config_sha256=config["sha256"], index_sha256=None, shared_files={}, total_unique_params=1024,
                stacks={"moe": dict(layer=0)}, experts=dict(implementation="prismaquant_grouped", sequence_batch=1),
                environment=env, tokenizer_sha256="a"*64, topology_sha256=old["sha256"], tensor_parallel=1,
                fixed_members={}, mtp_plan={"mtp": {}},
                expert_units={n: dict(expert=0, rows=16, cols=16) for n in block["members"]})
    previous = put("receipt/plan/inputs", plan)
    ids = {}
    for split, start in (("fit", 1), ("gate", 3)):
        path = tmp_path / split
        save_file({"input_ids": torch.tensor([[start, start+1]])}, path)
        ids[split+"_ids"] = file_pin(path)
    pins = dict(**ids, source_files=put("source", {}), fit_trace=put("fit_trace", {}),
                gate_trace=put("gate_trace", dict(ids_file_sha256=ids["gate_ids"]["sha256"])))
    inputs = dict(pins, image=GLM_IMAGE, environment=env, route_gate_population="on_policy",
                  plan_inputs=dict(previous, path="plan/inputs"), topology=dict(old, path="plan/topology"))
    trace = write(tmp_path, "route_tensor", b"teacher routes")
    receipt = put("receipt/routes", dict(inputs=inputs, routing_traces=trace))
    topology = put("current/topology", dict(blocks=[block]))
    plan.update(topology_sha256=topology["sha256"], environment=dict(env, serving=dict(image=QWEN4_IMAGE)))
    return plan, dict(pins, plan_inputs=put("current/plan", plan), topology=topology, routing_traces=trace,
                      route_capture=receipt)


def test_matching_route_pins_need_no_prior_plan_files(tmp_path, put, replanned_routes):
    plan, spec = replanned_routes
    receipt = read_pin(tmp_path, spec["route_capture"])
    for key in ("plan_inputs", "topology"):
        receipt["inputs"][key] = dict(spec[key], path="unmounted/" + key)
    spec["route_capture"] = put("matching", receipt)
    assert captured_trace(plan, spec, tmp_path) == spec["routing_traces"]
    with pytest.raises(ValueError, match="missing route capture inputs"):
        captured_trace(plan, dict(spec, route_capture=put("empty", {})), tmp_path)


@pytest.mark.parametrize("change", [
    dict(model="other"), dict(config_sha256="b"*64), dict(index_sha256="c"*64), dict(profile="other"),
    dict(architectures=[]), dict(model_type=None), dict(shared_files={"files": {}}), dict(total_unique_params=1025),
    dict(experts=dict(implementation="eager", sequence_batch=1)), dict(experts={}),
    dict(experts=dict(implementation="prismaquant_grouped", sequence_batch=2)),
    dict(stacks={"moe": dict(layer=False)}), dict(stacks={}), dict(tokenizer_sha256="b"*64), dict(tokenizer_sha256=None),
    dict(environment=dict(capture=dict(image=QWEN4_IMAGE, packages={"torch": "2"}))),
    dict(environment=dict(capture=dict(image=GLM_IMAGE, packages={"torch": "3"}))),
    dict(environment=[]), dict(environment=["capture"]),
])
def test_reused_routes_require_the_same_teacher(tmp_path, replanned_routes, change):
    plan, spec = replanned_routes
    with pytest.raises(ValueError, match="route capture has different plan_inputs"):
        captured_trace(plan | change, spec, tmp_path)


@pytest.mark.parametrize("case", ["members", "layer_index", "missing", "duplicate", "current_pin", "prior_pin",
                                  "same_plan", "missing_index", "receipt_packages", "environment_omitted",
                                  "environment_null", "environment_empty", "environment_list"])
def test_reused_routes_bind_both_topologies_and_capture(tmp_path, put, replanned_routes, case):
    plan, spec = replanned_routes
    receipt = read_pin(tmp_path, spec["route_capture"])
    inputs = receipt["inputs"]
    if case == "same_plan":
        inputs["plan_inputs"] = spec["plan_inputs"]
    elif case == "current_pin":
        plan["topology_sha256"] = "b"*64
    elif case == "prior_pin":
        previous = read_pin(tmp_path / "receipt", inputs["plan_inputs"])
        put("receipt/other", dict(previous, topology_sha256="b"*64))
        inputs["plan_inputs"] = file_pin(tmp_path / "receipt/other")
    elif case == "receipt_packages":
        inputs["environment"]["capture"]["packages"].clear()
    elif case == "environment_omitted":
        del inputs["environment"]
    elif case.startswith("environment_"):
        inputs["environment"] = {"environment_null": None, "environment_empty": {}, "environment_list": []}[case]
    elif case == "missing_index":
        del plan["index_sha256"]
    else:
        block, = read_pin(tmp_path, spec["topology"])["blocks"]
        blocks = {"members": [dict(block, members=["up", "gate"])], "layer_index": [dict(block, layer_index=False)],
                  "missing": [], "duplicate": [block, block]}[case]
        spec["topology"] = put("changed", dict(blocks=blocks))
        plan["topology_sha256"] = spec["topology"]["sha256"]
    spec["route_capture"] = put("receipt/replaced", receipt)
    field = "plan_inputs" if case.startswith("environment_") or case in ("missing_index", "receipt_packages") else "topology"
    with pytest.raises(ValueError, match=f"route capture has different {field}"):
        captured_trace(plan, spec, tmp_path)


def test_reused_routes_accept_legacy_capture_environment(tmp_path, put, replanned_routes):
    plan, spec = replanned_routes
    receipt = read_pin(tmp_path, spec["route_capture"])
    inputs = receipt["inputs"]
    previous = read_pin(tmp_path / "receipt", inputs["plan_inputs"])
    for doc in (plan, previous, inputs):
        del doc["environment"]
    inputs["plan_inputs"] = dict(put("receipt/legacy", previous), path="legacy")
    spec.update(plan_inputs=put("current/legacy", plan), capture_image=GLM_IMAGE,
                route_capture=put("receipt/routes-legacy", receipt))
    assert captured_trace(plan, spec, tmp_path) == spec["routing_traces"]


@pytest.mark.parametrize("key", ["plan_inputs", "topology"])
@pytest.mark.parametrize("damage", ["missing", "digest", "nonobject", "invalid"])
def test_reused_routes_authenticate_prior_files(tmp_path, put, replanned_routes, key, damage):
    plan, spec = replanned_routes
    receipt = read_pin(tmp_path, spec["route_capture"])
    ref = receipt["inputs"][key]
    path = tmp_path / "receipt" / ref["path"]
    if damage == "missing":
        path.unlink()
    elif damage == "digest":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        path.write_bytes(b"[]" if damage == "nonobject" else b"{")
        ref["sha256"] = file_sha256hex(path)
        if key == "topology":
            old = tmp_path / "receipt/plan/inputs"
            old.write_bytes(codec.encoded(dict(campaign_json(old.read_bytes()), topology_sha256=ref["sha256"])))
            receipt["inputs"]["plan_inputs"] = file_pin(old)
        spec["route_capture"] = put("receipt/replaced", receipt)
    with pytest.raises(ValueError, match=f"route capture has different {key}"):
        captured_trace(plan, spec, tmp_path)


@pytest.mark.parametrize(("stage", "fit_only"), [
    ("capture-hessians", False), ("capture-mtp-hessians", False), ("stage1", False), ("stage2", False),
    ("wire-shard", False), ("wire-shard", True),
])
def test_reused_routes_mount_prior_plan_read_only(tmp_path, campaign_checkout, put, replanned_routes,
                                                stage, fit_only, monkeypatch):
    plan, spec = replanned_routes
    prior, out = tmp_path / "receipt/plan", tmp_path / "jobs"
    request = dict(stage=stage, work_dir=str(tmp_path / "work"), experts_per_shard=1,
                   plan_inputs=spec.pop("plan_inputs"), topology=spec.pop("topology"), measurement=spec)
    if stage == "stage1":
        request["layers_per_shard"] = 1
        wire = tmp_path / "work/wire-moe-0-2"
        ref = write(wire, "wire", codec.encoded(dict(inputs=dict(block="moe", start=0, end=2))))
        write(wire, "wire-shard.pin.json", codec.encoded(ref))
    elif stage == "stage2":
        spec.update(phases=dict(prompt=dict(windows=[0], context_length=2)))
        request.update(arms=dict(arm=dict(checkpoint=plan["model"], placement=dict(layout="uniform"),
                                          assignment=put("assignment", dict.fromkeys(("gate", "up"), BF + "_R1024")))))
    if fit_only:
        for key in ("gate_ids", "fit_trace", "gate_trace"):
            del spec[key]
        spec["route_gate_population"] = "standard_text"
    jobs(request, tmp_path, out, out)
    row, = campaign_json((out / "jobs.json").read_bytes())
    launch = campaign_json(row["argv"][4].encode())["container"]
    assert launch["image"] == (QWEN4_IMAGE if stage in ("stage2", "wire-shard") else GLM_IMAGE)
    if stage == "wire-shard":
        assert all(m["target"] != str(prior) for m in launch["mounts"])
        return
    assert dict(source=str(prior), target=str(prior), readonly=True) in launch["mounts"]
    payload = read_pin(out, row["spec"])
    if stage == "stage1":
        assert len(payload["shards"]) == 1
    trace = captured_trace(plan, payload, out)
    assert Path(trace["path"]).read_bytes() == b"teacher routes"
    spec["source_digest_cache"] = str(prior / "cache")
    with pytest.raises(ValueError, match="route capture overlaps"):
        jobs(request, tmp_path, out, out)
    del spec["source_digest_cache"]
    monkeypatch.setattr("prismaquant.pact_campaign_jobs.PACT_PROTECTED_TARGETS", (prior.parent,))
    with pytest.raises(ValueError, match="route capture overlaps"):
        jobs(request, tmp_path, out, out)


def test_tp2_menu_requires_qualified_rank_geometry():
    from prismaquant.pact_campaign_plan import measure_activation_k, rank_shape, wire_unit_shapes

    shape = (2048, 2048)
    fmt = "PQ_FP8_R1024@e4m3_per_row_unfloored_t2"
    plan = dict(tensor_parallel=2, tp_axes={"q": "column"}, rank_shapes={"q": (1024, 2048)})
    assert wire_unit_shapes(plan) == {"q": shape}
    with pytest.raises(ValueError) as runtime:
        require_full_activation_k(fmt, "e4m3_per_row_unfloored_t2", True)
    verdict = measure_activation_k({fmt: "e4m3_per_row_unfloored_t2"})
    assert verdict[fmt] == {"full_k": None, "sharded_k": str(runtime.value)}
    bf16 = "PQ_BF16_R1024"
    for candidate, axis in ((fmt, "column"), (fmt, "row"), (bf16, "column")):
        with pytest.raises(ValueError, match="rank sharding requires qualified runtime geometry"):
            rank_shape(candidate, shape, 2, axis, "dense")
    assert rank_shape(bf16, shape, 1, "column", "dense") == shape
    assert measure_activation_k({bf16: "bf16_unquantized"})[bf16] == {"full_k": None, "sharded_k": None}
    with pytest.raises(KeyError, match="unknown_operator"):
        measure_activation_k({bf16: "unknown_operator"})


def test_placement_and_job_specs_run_outside_spec_directory(tmp_path, campaign_checkout):

    dense, a, b = "dense", "moe.0", "moe.1"
    blocks = [{"module": dense, "members": [dense], "candidate_formats": [["a", "D_R832"]]},
              {"module": "moe", "members": [a, b], "candidate_formats": [["b", "D_R1024"]]}]
    topo = write(tmp_path, "topo.json", codec.encoded(dict(blocks=blocks)))
    plan = write(tmp_path, "plan.json", codec.encoded(dict(topology_sha256=topo["sha256"], tensor_parallel=1,
        model=str(tmp_path),shared_files={},fixed_members={}, stacks={"moe": {}}, expert_units={a: {"expert": 0}, b: {"expert": 1}})))
    recipe = dict(topology=topo, arms=dict(endpoint=dict(layout="uniform", pattern=[0], run_length=1)))
    write(tmp_path, "recipe.json", codec.encoded(recipe))
    campaign_main(["placements", str(tmp_path/"recipe.json"), str(tmp_path/"placements")])
    assert campaign_json((tmp_path/"placements/endpoint.json").read_bytes()) == {dense:"D_R832", a:"D_R1024", b:"D_R1024"}
    fit = write(tmp_path, "fit", b"draws")
    jobs = dict(stage="wire-shard", image="local/test@sha256:" + "2"*64, experts_per_shard=1,
                measurement=dict(fit_ids=fit), work_dir=str(tmp_path/"run"), topology=topo, plan_inputs=plan)
    write(tmp_path, "jobspec.json", codec.encoded(jobs))
    campaign_main(["jobs", str(tmp_path/"jobspec.json"), str(tmp_path/"jobs")])
    descriptors = campaign_json((tmp_path/"jobs/jobs.json").read_bytes())
    actual = []
    for descriptor in descriptors:
        launch = campaign_json(descriptor["argv"][4].encode())
        assert launch["env"]["PYTHONPATH"] == "/workspace"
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


def test_heldout_window_reads_full_teacher_vocabulary(tmp_path):
    from math import log
    def probe(probabilities):
        logits = torch.tensor(probabilities, dtype=torch.float64).log().expand(3, -1)
        return SimpleNamespace(rank=0, hidden=logits, score_logits=lambda x: (x, {}))

    tokens = [0, 1, 0]
    path = tmp_path / "teacher.npy"
    teacher = score_window(probe([0.25, 0.25, 0.5]), tokens, path, None)
    assert teacher["token"] == 2 and teacher["nll"] == pytest.approx(log(4))
    ref = file_pin(path)
    arm = score_window(probe([0.125, 0.125, 0.75]), tokens, tmp_path/"arm.npy", ref)
    assert arm["nll"] == pytest.approx(log(8))
    assert arm["kl"] == pytest.approx(0.5 * log(2) + 0.5 * log(2 / 3))
    with pytest.raises(ValueError, match="teacher window digest"):
        score_window(probe([0.125, 0.125, 0.75]), tokens, tmp_path/"arm.npy", dict(ref, sha256="0"*64))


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
    fmt = "PQ_BF16_R1024"
    args = (model, torch.tensor([[0,1],[2,1]]), {"ple":model.proj}, None, None,
            {("ple",fmt):model.proj.weight}, [fmt], {}, 2, 5774)
    assert measure_full_model(*args)[0] == {("ple",fmt):0.}
    assert measure_full_model(*args[:7], {"ple":0.125}, *args[8:])[0] == {("ple",fmt):0.}
    with pytest.raises(ValueError, match="dense owner marked unrouted"):
        measure_full_model(*args, unrouted=frozenset({"ple"}))
    model.factor = 0.
    with pytest.raises(ValueError, match="nonzero cotangent"):
        measure_full_model(*args)


def test_serving_refuses_writable_shared_shard(tmp_path):
    from prismaquant.pact_campaign_offload import bind_shared_view
    original = tmp_path/"original"
    original.write_bytes(b"rows")
    os.link(original, tmp_path/"shard")
    shared = dict(files={"shard":dict(sha256=file_sha256hex(original), source=str(original))}, weight_map={"table":"shard"})
    with pytest.raises(ValueError, match="read-only"):
        bind_shared_view(shared, tmp_path, shared["weight_map"])


def test_teacher_window_reads_the_open_file_and_refuses_invalid_inputs(tmp_path):
    import numpy as np
    hidden = torch.tensor([[3., 1.], [4., 2.], [0., 1.]])
    path, other = tmp_path/"gold.npy", tmp_path/"other.npy"
    original = hidden[:-1].double().log_softmax(-1).numpy()
    np.save(path, original)
    np.save(other, original[:, ::-1])
    pin = file_pin(path)
    def replace(batch):
        if other.exists():
            other.replace(path)
        return batch, {}
    def run(ref):
        probe = SimpleNamespace(rank=0, hidden=hidden, score_logits=replace)
        return score_window(probe, [0, 1, 0], tmp_path/"arm.npy", ref)
    assert run(pin)["kl"] == 0. and not other.exists()
    with pytest.raises(ValueError, match="teacher window digest"):
        run(pin)
    other.symlink_to(path)
    with pytest.raises(OSError):
        run(dict(file_pin(path), path=other))
    other.unlink()
    with pytest.raises(ValueError, match="regular file"):
        run(dict(pin, path=os.devnull))
    with pytest.raises(ValueError, match="byte count"):
        run(dict(pin, byte_count=1))
    with pytest.raises(ValueError, match="dtype"):
        run(dict(pin, dtype="bfloat16"))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="byte count"):
        run(file_pin(path))


def test_teacher_window_folds_dot_dot_through_directories_and_refuses_symlinks(tmp_path, monkeypatch):
    """#6186: a relative ``..`` path opens; a ``..`` after a symlink, or a symlink component, refuses."""
    from prismaquant.pact_campaign_gold import _open_window
    (tmp_path/"sub").mkdir()
    (tmp_path/"w.npy").write_bytes(b"x")
    (tmp_path/"sub"/"w.npy").write_bytes(b"y")
    (tmp_path/"link").symlink_to(tmp_path/"sub")
    monkeypatch.chdir(tmp_path)
    with _open_window("sub/../w.npy", "rb") as stream:
        assert stream.read() == b"x"
    with pytest.raises(ValueError, match="crosses a symlink"):
        _open_window("sub/../link/../w.npy", "rb")
    for refused in ("link/w.npy", "sub/../link/w.npy"):
        with pytest.raises(OSError):
            _open_window(refused, "rb")


_TEACHER_WINDOW = dict(path="window-0.npy", sha256="a"*64, byte_count=1, dtype="float64", shape=[2, 3])
_TEACHER_INDEX = dict(scope_digest="s", gate_ids_sha256="g", model_sha256="m", stored_dtype="float64",
                      shape=[2, 2, 3], vocab_size=3, windows=[_TEACHER_WINDOW] * 2)


@pytest.mark.parametrize("malformed", [
    *({k: v for k, v in _TEACHER_INDEX.items() if k != key} for key in _TEACHER_INDEX),
    _TEACHER_INDEX | {"vocab_size": "3"}, _TEACHER_INDEX | {"shape": None}, _TEACHER_INDEX | {"windows": [None] * 2},
    _TEACHER_INDEX | {"windows": [{k: v for k, v in _TEACHER_WINDOW.items() if k != "path"}] * 2}, [],
    *(_TEACHER_INDEX | {"windows": [_TEACHER_WINDOW | {"path": p}] * 2} for p in ("../window-0.npy", "..", 0)),
])
def test_teacher_index_refuses_malformed_metadata_as_value_error(malformed):
    """#6186: a missing or malformed key of ``teacher_logits.json`` refuses as ``ValueError``, never ``KeyError``."""
    from prismaquant.pact_campaign_gold import teacher_index
    scope, ids = SimpleNamespace(digest=lambda: "s", checkpoint_sha256="m"), [[0, 1, 2]] * 2
    teacher_index(_TEACHER_INDEX, scope, "g", ids)
    with pytest.raises(ValueError):  # ``KeyError`` is not a ``ValueError``
        teacher_index(malformed, scope, "g", ids)


@pytest.mark.parametrize("served", [False, True], ids=["teacher", "served"])
@pytest.mark.parametrize("interrupted", [False, True], ids=["complete", "interrupted"])
def test_score_window_closes_one_stream(tmp_path, monkeypatch, served, interrupted):
    import numpy as np
    from prismaquant import pact_campaign_gold as gold

    logits = torch.tensor([[2., 1.]], dtype=torch.float64).expand(18, -1)
    destination = tmp_path / "window.npy"
    teacher = None
    streams, chunks = [], []
    if served:
        source = tmp_path / "teacher.npy"
        np.save(source, logits[:-1].log_softmax(-1).numpy())
        teacher = file_pin(source)
    open_window = gold._open_window
    def track(*args):
        stream = open_window(*args)
        streams.append(stream)
        return stream
    monkeypatch.setattr(gold, "_open_window", track)

    def score(batch):
        assert not streams[0].closed
        if served and chunks:
            assert streams[0].tell() == source.stat().st_size - (17-sum(chunks))*16
        chunks.append(len(batch))
        if interrupted and len(chunks) == 3:
            raise RuntimeError("scoring interrupted")
        return batch, {}

    probe = SimpleNamespace(rank=0, hidden=logits, score_logits=score)
    if interrupted:
        with pytest.raises(RuntimeError, match="scoring interrupted"):
            score_window(probe, [0] * 18, destination, teacher)
    else:
        result = score_window(probe, [0] * 18, destination, teacher)
        assert result["vocab_size"] == 2 and result["token"] == 0
        if served:
            assert result["kl"] == pytest.approx(0., abs=1e-14)
        else:
            np.testing.assert_array_equal(np.load(destination), logits[:-1].log_softmax(-1).numpy())
    assert chunks == [16, 1, 1]
    assert len(streams) == 1 and streams[0].closed


def test_local_census_geometry_includes_each_rank_role():
    from prismaquant.pact_campaign_plan import local_geometry
    dense = dict(member_order=["q","k"], source_roles=[dict(rows=1024,cols=512),dict(rows=256,cols=512)])
    assert local_geometry(dense, dict(tensor_parallel=1)) == ([1024,256], (1280,512))
    for shapes, geometry in (({"q":[512,512], "k":[128,512]}, ([512,128], (640,512))),
                             ({"q":[1024,256], "k":[256,256]}, ([1024,256], (1280,256)))):
        assert local_geometry(dense, dict(tensor_parallel=2, rank_shapes=shapes)) == geometry
    with pytest.raises(ValueError, match="missing rank shape for k"):
        local_geometry(dense, dict(tensor_parallel=2, rank_shapes={"q": [512,512]}))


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
    fmt = "PQ_BF16_R1024"
    args = (model, torch.tensor([[0,1]]), {}, (model.experts, {"gate_up":{0:("gate","up")}}),
            lambda _: (ids,weights), {(n,fmt):torch.eye(3) for n in ("gate","up")}, [fmt], {}, 2, 5774)
    with pytest.raises(ValueError, match="nonzero cotangent.*up"):
        measure_full_model(*args)
    with pytest.raises(ValueError, match="trace-unrouted owner received a gradient"):
        measure_full_model(*args, unrouted=frozenset({"up"}))
    with pytest.raises(ValueError, match="received no gradient"):
        measure_full_model(*args[:5], args[5] | {("absent", fmt):torch.eye(3)}, *args[6:])


def test_served_index_pins_metadata_and_tensor_mapping(tmp_path):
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
    with pytest.raises(ValueError, match="tail.eta"):
        select({"tail_eta":eta}, tmp_path, tmp_path)


def test_export_refuses_unauthenticated_rank_frames(tmp_path):
    file = tmp_path / "model.safetensors"
    save_file({"head": torch.tensor([7, 11])}, file)
    config = write(tmp_path, "config.json", b"{}")
    binding = dict(tensors={"head": file.name}, files={file.name: file_sha256hex(file)},
                   index_sha256=None, config_sha256=config["sha256"])
    plan = dict(shared_files={}, tensor_parallel=1)
    bind_export(tmp_path, plan, binding)
    frames = [{"head": {"head": dict(bytes=8, sha256=digit * 64)}} for digit in "ab"]
    for supplied in (binding, binding | {"rank_frames": frames}):
        with pytest.raises(ValueError, match="a multi-rank export needs authenticated rank frame evidence"):
            bind_export(tmp_path, plan | {"tensor_parallel": 2}, supplied)


@pytest.mark.parametrize("loader", ["pt","auto"])
def test_serving_only_opens_authenticated_safetensors(loader):
    from tools.pact_runtime_measure import serving_options
    plan = dict(shared_files={}, tensor_parallel=1)
    with pytest.raises(ValueError, match="safetensors"):
        serving_options(plan, dict(checkpoint="/weights", engine_options=dict(load_format=loader)))
    assert serving_options(plan, dict(checkpoint="/weights"))["load_format"] == "safetensors"


@pytest.mark.parametrize("case", ["extra-shard", "unbound-shard"])
def test_export_binding_checks_every_shard(tmp_path, case, put):
    shard = tmp_path/"model.safetensors"
    save_file({"head": torch.ones(2)}, shard)
    plan, files = dict(tensor_parallel=1, shared_files={}), {shard.name: file_sha256hex(shard)}
    binding = dict(tensors={"head": shard.name}, files={}, config_sha256=put("config.json", {})["sha256"], index_sha256=None)
    if case == "extra-shard":
        save_file({"hidden": torch.zeros(2)}, tmp_path/"extra.safetensors")
        index = put("model.safetensors.index.json", {"weight_map": binding["tensors"]})
        binding.update(files=files, index_sha256=index["sha256"])
    with pytest.raises(ValueError, match="inventory" if case == "extra-shard" else "served body"):
        bind_export(tmp_path, plan, binding)
    if case == "unbound-shard":
        bind_export(tmp_path, plan, dict(binding, files=files))


@pytest.mark.parametrize("tampered", range(4))
def test_export_binding_checks_the_layout_of_each_shard(tmp_path, put, tampered):
    shards = [tmp_path/f"model-{i}.safetensors" for i in range(4)]
    for i, shard in enumerate(shards):
        save_file({f"w{i}": torch.full((64,), float(i))}, shard)
    tensors = {f"w{i}": shard.name for i, shard in enumerate(shards)}
    binding = dict(tensors=tensors, files={s.name: file_sha256hex(s) for s in shards},
                   config_sha256=put("config.json", {})["sha256"],
                   index_sha256=put("model.safetensors.index.json", {"weight_map": tensors})["sha256"])
    plan = dict(tensor_parallel=1, shared_files={})
    bind_export(tmp_path, plan, binding)  # Legacy digest-only binding.
    binding.update(file_sizes={s.name: s.stat().st_size for s in shards},
                   tensor_layout_sha256=codec.sha256(dict.fromkeys(tensors, ["F32", [64], 256])))
    data = bytearray(shards[tampered].read_bytes())
    data[-1] ^= 1
    shards[tampered].write_bytes(data)
    bind_export(tmp_path, plan, binding)
    shards[tampered].write_bytes(data.replace(b'"F32"', b'"I32"'))
    with pytest.raises(ValueError, match="layout"):
        bind_export(tmp_path, plan, binding)


def test_stage4_plan_precedes_model_load(tmp_path):
    from prismaquant.pact_campaign_gold import stage4_scope
    scope = receipt_fixture(tmp_path)["scope"]
    scope["operators"] = {"q":op_row(BF,"q",["q"],[1024])}
    spec = dict(scope=write(tmp_path, "measured.json", codec.encoded(scope)),plan_inputs={"sha256":"f"*64})
    with pytest.raises(ValueError, match="plan differs"):
        stage4_scope(spec,tmp_path)


def _world_scope(world, **fields):
    """A Stage 2 scope records its world, tp * ep, as tensor_parallel, with one operator for each world rank."""
    return SimpleNamespace(tensor_parallel=world, rank_ownership=tuple(f"rank{r}" for r in range(world)),
                           operators={f"op{r}": SimpleNamespace(rank=r) for r in range(world)}, **fields)


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_stage4_export_metadata_passes_promotion_and_selection(tp, ep):
    """Gold and select write the physical TP x EP scope. Promotion and frontier selection read it."""
    from prismaquant.pact_campaign_gold import campaign_export_metadata
    from prismaquant.pact_v2_promotion import _validate_export_metadata
    from prismaquant.serving_scope_metadata import recipe_serving_metadata

    world, assignment = tp * ep, {"q": "PQ_FP8_R1024"}
    export = campaign_export_metadata(_world_scope(world, execution_mode="eager", serve_mode="resident"),
                                      plan=dict(tensor_parallel=tp, expert_parallel=ep),
                                      image="local/vllm@sha256:" + "a" * 64, platform="sm_121",
                                      modules={"q": {"member_order": ["q"]}}, assignment=assignment, manifest={})
    served = export["serving_scope"]
    assert (served.get("tp_degree", 1), served.get("ep_degree", 1), served.get("world_size", tp)) == (tp, ep, world)
    receipt = SimpleNamespace(live_resident_bytes=[64] * world, serve_mode="resident")

    def promote_and_select(scope):
        export["serving_scope"] = scope
        receipt.export_metadata_sha256 = codec.sha256(export)
        _validate_export_metadata(export, receipt, assignment)
        return recipe_serving_metadata({"serving_scope": scope})["serving_scope"]

    assert promote_and_select(served) == served
    bare = {k: v for k, v in served.items() if k not in ("ep_degree", "world_size")}  # a legacy TP-only scope
    for bad in (dict(bare, ep_degree=ep), dict(bare, world_size=world), dict(bare, ep_degree=True, world_size=tp),
                dict(bare, ep_degree=ep, world_size=world + 1), dict(bare, ep_degree=2 * ep, world_size=2 * world),
                *([bare] if ep > 1 else []), *([{k: v for k, v in served.items() if k != "tp_degree"}] if tp > 1 else [])):
        with pytest.raises(ValueError, match="ep_degree|differs from the served rank count"):
            promote_and_select(bad)


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_ep_world_holds_one_tp_sharded_lookup_in_each_group(tp, ep):
    """One CPU. World rank r holds TP shard r % tp of the selected lookup, in the gold inventory and in select."""
    from prismaquant.pact_campaign_gold import _gold_inventory
    from prismaquant.pact_embedding import lookup_bytes, verify_lookup_storage

    world, fmt, runtime = tp * ep, "BF16", "model.embed_tokens"
    shards = lookup_bytes(fmt, [96, 64], tp)
    plan = dict(tensor_parallel=tp, expert_parallel=ep, embedding=dict(
        owner=EMB, runtime_module=runtime, shape=[96, 64], formats=[fmt], resident_bytes_by_rank={fmt: shards}))

    def rows(sizes):
        ranks = [dict(rank=r, tp_rank=r % tp, ep_rank=r // tp) for r in range(world)]
        return [dict(rank, resident_cuda_bytes=size, backings=[dict(rank, backing="lookup", byte_count=size, owners=[
            dict(operator=f"rank{rank['rank']}/stock" if rank["rank"] else "stock", module=runtime)])])
            for rank, size in zip(ranks, sizes, strict=True)]

    sizes = [shards[r % tp] for r in range(world)]
    resident, backings = _gold_inventory(rows(sizes), _world_scope(world), [{}] * world, plan, {EMB: fmt})
    census = [{k: row[k] for k in ("rank", "byte_count", "owners")} for row in backings]  # select reads the arm census
    assert resident == sizes and verify_lookup_storage(plan, {EMB: fmt}, census) is None
    wrong = [*sizes[:-1], sizes[-1] + 2]
    with pytest.raises(ValueError, match="resident bytes"):
        _gold_inventory(rows(wrong), _world_scope(world), [{}] * world, plan, {EMB: fmt})
    with pytest.raises(ValueError, match="resident bytes"):
        verify_lookup_storage(plan, {EMB: fmt}, [dict(row, byte_count=size) for row, size in zip(census, wrong)])


def test_workload_checks_batch_context_and_all_ranks():
    phase = "M4"
    labels = [{"module":"op0"}, {"module":"op1"}]
    modules = {"module": {"format": "PQ_BF16_R1024", "contract": "BF16", "roles": [{"q256": 1024}]}}
    scope = SimpleNamespace(tensor_parallel=2, rank_ownership=("rank0", "rank1"), phases={phase:SimpleNamespace(M=4,batch_size=2,context_length=2)},
        operators={f"op{i}":SimpleNamespace(rank=i,modules=("module",), launches={phase:("kernel","native")},
                                           activation_contract="BF16", structure="dense", reference_rungs=(1024,),
                                           formats=("PQ_BF16_R1024",)) for i in range(2)})
    windows = [[10,11,12,13],[20,21,22,23]]
    coords = {phase:dict(windows=[1,0],context_length=2)}
    record = dict(symbol="kernel",decoder="native",platform="chip",contract="BF16")
    def forward(prompts, **kwargs):
        assert prompts == [[20,21],[10,11]]
        return [dict(rank=i, records={"module":record}) for i in range(2)], None
    launch = ["kernel", "native", "BF16", "chip"]
    launches = {(op, phase): launch for op in scope.operators}
    plan = dict(tensor_parallel=2)
    assert run_workload([phase],coords,windows,scope,modules,labels,launches,forward,plan=plan)[0] == {
        phase:dict(coordinates=coords[phase], ranks=[{"op0":launch},{"op1":launch}])}
    with pytest.raises(ValueError, match="coordinates"):
        run_workload([phase], {phase:dict(windows=[0],context_length=4)}, windows,scope,modules,labels,launches,forward,plan=plan)
    with pytest.raises(ValueError, match="incomplete workload dispatch"):
        run_workload([phase],coords,windows,scope,modules,labels,launches,
            lambda *a,**k: ([dict(rank=0,records={"module":record}),dict(rank=1,records={})],None), plan=plan)
    scope.operators["op1"].reference_rungs = (1088,)
    with pytest.raises(ValueError, match="workload candidate differs for op1"):
        run_workload([phase], coords, windows, scope, modules, labels, launches, forward, plan=plan)
    scope.operators["op1"].reference_rungs = (1024,)
    scope.operators["op1"].structure = "routed_moe"
    with pytest.raises(ValueError, match="workload structure differs for op1"):
        run_workload([phase], coords, windows, scope, modules, labels, launches, forward, plan=plan)


def test_static_cost_uses_the_served_scale_and_calibration():
    from prismaquant.pact_campaign_prices import bind_static_costs
    fmt = "PQ_FP4_R896"
    info = dict(format=fmt,contract="e2m1_group16_ue4m3_static",input_global_scale=2.0)
    scales = {"sha256":"a"*64}
    entry = dict(b2=0.125,input_global_scale=2.,input_scales_sha256=scales["sha256"])
    bind_static_costs(info, ["up"], {"up":{fmt:entry}}, scales, {"dense":2.})
    for change in ({"input_global_scale":1.}, {"input_scales_sha256":"b"*64}):
        with pytest.raises(ValueError,match="B2 activation scale"):
            bind_static_costs(info, ["up"], {"up":{fmt:entry|change}}, scales, {"dense":2.})


@pytest.mark.parametrize("stage", ["replay", "stage1", "stage2"])
def test_campaign_refuses_dl380_measurement_before_opening_inputs(tmp_path, monkeypatch, capsys, stage):
    monkeypatch.setattr("socket.gethostname", lambda: "dl380g10")
    with pytest.raises(SystemExit) as exc:
        campaign_main([stage, str(tmp_path/"unopened"), str(tmp_path/"out")])
    assert exc.value.code == 2 and "#5489" in capsys.readouterr().err
    assert not (tmp_path/"out").exists()


def test_campaign_solve_allowed_on_dl380(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("socket.gethostname", lambda: "dl380g10")
    with pytest.raises(SystemExit) as exc:
        campaign_main(["solve", str(tmp_path/"missing.json"), str(tmp_path/"out")])
    err = capsys.readouterr().err
    assert exc.value.code == 2 and "#5489" not in err and "missing.json" in err
    assert not (tmp_path/"out").exists()


def test_trace_index_finds_all_prefix_ends_with_linear_key_work():
    visits = Counter()
    class Name(int):
        def __hash__(self):
            visits["hash"] += 1
            return int.__hash__(self)

        def __eq__(self, other):
            visits["compare"] += 1
            return int.__eq__(self, other)

    names = list(map(Name, reversed(range(300))))
    trace = TraceIndex(iter(names))
    assert trace.prefix(None) == names
    for end, name in enumerate(names, 1):
        assert trace.prefix(int(name)) == names[:end]
    assert visits.total() <= 3 * len(names)
    with pytest.raises(ValueError, match="missing"):
        trace.prefix(301)
    with pytest.raises(ValueError, match="duplicate"):
        TraceIndex(["a", "b", "a"])


@pytest.mark.parametrize("with_head", [False, True])
def test_whole_forward_and_prefix_close_at_the_last_measured_owner(with_head):
    from tools.pact_runtime_live import PrefixComplete

    probe = LiveProbe.__new__(LiveProbe)
    terminal = "lm_head" if with_head else "second"
    names = ["body", terminal]
    clock, events = [0], []
    def event():
        t = clock[0]
        events.append(t)
        return SimpleNamespace(t=t, elapsed_time=lambda end: end.t - t)
    probe.event = event
    probe.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None), is_tensor=torch.is_tensor)
    probe.rank, probe.position_channels = 0, 1
    probe.live, probe.variable = dict.fromkeys(names), set(names)
    probe.inputs, probe.outputs, probe.counts = {}, {}, Counter()
    ids, positions = torch.tensor([7]), torch.arange(1)
    def apply(layer, x):
        clock[0] += 2 if layer == "body" else 3
        probe.counts[layer] += int(bool(probe.mode) and not probe.cut)
        return x
    def run(mode, cut=None):
        events.clear()
        probe.begin(mode, [[7]], {}, cut)
        probe.before(None, ())
        body = probe.wrap("body", "body", apply)
        try:
            body("body", ids)
            if not with_head:
                probe.wrap(terminal, terminal, apply)(terminal, ids)
        except PrefixComplete:
            assert cut == "body"
        probe.after(None, (), dict(input_ids=ids, positions=positions), ids)
        if with_head:
            probe.wrap(terminal, terminal, apply)(terminal, ids)
        return probe.finish()
    run("capture")
    assert run("whole")["whole"] == 5 and len(events) == 2
    assert run("joined")["joined"] == {terminal: 5} and len(events) == (5 if with_head else 6)
    prefix = run("left", "body")
    assert prefix == dict(rank=0, order=["body"], whole=2, elapsed={"body": 2}, joined={}, records={})
    probe.variable = {terminal}
    assert run("capture")["order"] == [terminal]
    assert run("left", "body") == dict(rank=0, order=[], whole=2, elapsed={}, joined={}, records={})


def test_qwen_text_positions_check_each_channel_and_request():
    probe = LiveProbe.__new__(LiveProbe)
    probe.mode, probe.prompts, probe.position_channels = "whole", [[7, 8], [9]], 3
    probe.cut, probe.live, probe.handles = False, {}, {}
    probe.event = lambda: None
    pos = torch.tensor([[0, 1, 0]] * 3)
    def observe(positions):
        probe.hidden = None
        probe.after(None, (), dict(input_ids=torch.tensor([7, 8, 9]), positions=positions), None)
    observe(pos)
    for i in range(3):
        wrong = pos.clone()
        wrong[i, -1] = 2
        with pytest.raises(ValueError):
            observe(wrong)
    for wrong in (pos[0], pos[:2], pos.T.contiguous(), torch.cat([pos, pos[:1]])):
        with pytest.raises(ValueError):
            observe(wrong)


@pytest.mark.parametrize("other_plan", [None, "b"*64])
def test_cost_table_refuses_unbound_or_different_teacher_plan(tmp_path, other_plan):
    doc = dict(weights_sha256="c"*64, routing_traces_sha256=None, fit_ids_sha256="d"*64,
        total_seqs=2, k_probes=1, seed_base=42, seq_len=2, token_scope="all",
        gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher", temperature=1., components=["W","A","WA"],
        per_unit={"q":{"bf16":{"b2":2.}}})
    if other_plan:
        doc["plan_inputs_sha256"] = other_plan
    scope = SimpleNamespace(profile_sha256="a"*64, checkpoint_sha256="c"*64, routing_trace_sha256=None)
    receipt = SimpleNamespace(scope=scope, evidence={"fit_ids":SimpleNamespace(sha256="d"*64)})
    with pytest.raises(ValueError, match="plan"):
        cost_table({"sensitivity":[write(tmp_path, "cost.json", codec.encoded(doc))]}, tmp_path, receipt)


@pytest.mark.parametrize(("case", "refusal"), [
    ("reversed", None), ("impossible", "equal family counts"), ("counts", "equal family counts"),
    ("wrong-pin", "different execution order census"), ("no-pin", "needs the measured execution order"),
    ("wrong-layout", "layout differs"), ("pair-mismatch", "held-out family counts differ"),
    ("pair-match", None), ("pair-fit", None), ("pair-held", None),
    ("pair-cut", "missing 1/2"), ("pair-cut-only", "missing 1/2"), ("pair-uniform", "missing 2/2"),
    ("pair-order", "different execution orders"), ("default-fp8", None),
    ("unknown-fp8", "placement choice outside model.layers.0.mlp.gate_up_proj"),])
def test_stage2_placements_follow_the_pinned_rank_trace(tmp_path, put, campaign_checkout, case, refusal):
    from prismaquant.pact_campaign_jobs import plan_placements

    fp8, bf16 = "PQ_FP8_R1024", "PQ_BF16_R1024"
    fp8_default = fp8 + "@fp8_per_token_dynamic"
    paired = case.startswith("pair")
    layers, roles = (5, ("down",)) if paired else (2, ("gate_up", "down"))
    order = [f"model.layers.{i}.mlp.{role}_proj" for i in range(layers) for role in roles]
    limited = set()
    if not paired:
        limited.update((order[1 if case == "impossible" else 0], "lm_head"))
        order.append("lm_head")
    blocks = [dict(module=m, group_name=m.split(".")[-1], members=[m], candidate_formats=[[f, f] for f in
                   ([fp8] if m in limited else [fp8, bf16])]) for m in order]
    topo = put("topology", dict(blocks=blocks, fixed_wire_manifest={"lm_head": fp8} if paired else {}))
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text("{}")
    plan = put("plan", dict(tensor_parallel=1, topology_sha256=topo["sha256"], model=str(tmp_path / "model"),
                            shared_files={}, fixed_members={}, stacks={}, expert_units={}))
    measurement = dict(plan_inputs_sha256=plan["sha256"], split="fit", phases={"p":{"windows":[1],"context_length":4}}, reps=1)
    census = put("census", dict(measurement=measurement, rank=0, placement=dict(layout="uniform"), checkpoint_manifest_sha256="f"*64))
    def pin_order(name, seq):
        tr = put("trials-"+name, dict(census_sha256=census["sha256"], measurement=measurement, rows=[dict(order=seq, phase="p", rep=0)]))
        return put("order-"+name, dict(ranks=[dict(census=census, trials=tr)], manifest_sha256="f"*64))
    execution, alternating = pin_order("a", order), [fp8, bf16, fp8, bf16, fp8]
    pattern = {"impossible": [fp8, fp8, bf16, bf16, fp8], "counts": [fp8, fp8, fp8, bf16, fp8], "default-fp8": [fp8_default], "unknown-fp8": ["PQ_INVALID@fp8_per_token_dynamic"]}.get(case, alternating)
    layout = "uniform" if case in ("default-fp8", "unknown-fp8") else ("blocked" if case in ("impossible", "counts", "wrong-layout") else "alternating")
    arms = {"arm": (layout, pattern)}
    if paired:
        cut = [fp8, fp8, fp8, bf16, bf16]
        held = {"pair-order": cut, "pair-mismatch": [bf16, fp8, bf16, fp8, bf16]}.get(case, alternating)
        fit = cut if case.startswith("pair-cut") else [fp8, fp8, bf16, fp8, bf16]
        arms = {"fit": ("blocked", fit), "held": ("alternating", held)}
        if case == "pair-uniform":
            arms["fit"] = "uniform", [fp8] * len(order)
        if case in ("pair-fit", "pair-held", "pair-cut-only"):
            arms.pop("fit" if case == "pair-held" else "held")
    request = dict(plan_inputs=plan, topology=topo, execution_order=execution,
                   arms={n: dict(layout=ly, run_length=1, pattern=pat) for n, (ly, pat) in arms.items()})
    if case == "wrong-pin":
        request["plan_inputs"] = put("other", dict(tensor_parallel=1, topology_sha256=topo["sha256"]))
    elif case == "no-pin":
        del request["execution_order"]
    out = tmp_path/"out"
    if case != "pair-order":
        with pytest.raises(ValueError, match=refusal) if refusal else nullcontext():
            plan_placements(request, tmp_path, out)
        assert (out/"placements.json").exists() == (refusal is None)
        if not refusal:
            for name, arm in campaign_json((out/"placements.json").read_bytes()).items():
                assert arm["placement"]["execution_order"]["sha256"] == execution["sha256"]
                assert [read_pin(out, arm["assignment"])[m] for m in order] == ([fp8]*len(order) if case == "default-fp8" else arms[name][1])
    if case not in ("wrong-pin", "no-pin", "default-fp8", "unknown-fp8"):
        alt = pin_order("b", [order[i] for i in (0, 3, 1, 4, 2)]) if case == "pair-order" else execution
        submitted = {n: dict(checkpoint=str(tmp_path/"model"), placement=dict(layout=ly, execution_order=alt if n == "held" else execution),
                             assignment=put(n+".json", dict(zip(order, pat, strict=True)))) for n, (ly, pat) in arms.items()}
        job_spec = dict(stage="stage2", topology=topo, plan_inputs=plan, work_dir=str(tmp_path/"work"), measurement={},
                        image=GLM_IMAGE)
        with pytest.raises(ValueError, match=refusal) if refusal else nullcontext():
            jobs(job_spec | dict(arms=submitted), tmp_path, out/"jobs", out/"jobs")
        assert (out/"jobs/jobs.json").exists() == (refusal is None)
        if case == "pair-cut-only":
            jobs(job_spec, tmp_path, out/"row", out/"row", stage2_arm=("fit", submitted["fit"]))
            row, = campaign_json((out/"row/jobs.json").read_bytes())
            assert row["name"] == "stage2-fit"
        if not refusal:
            assert {j["name"] for j in campaign_json((out/"jobs/jobs.json").read_bytes())} == {f"stage2-{a}" for a in arms}


def _placement_trace(put, blocks, fixed=None, **model):
    topology = put("topology", dict(blocks=blocks[::-1], fixed_wire_manifest=fixed or {}))
    plan = put("plan", dict(tensor_parallel=1, topology_sha256=topology["sha256"], **model))
    measurement = dict(plan_inputs_sha256=plan["sha256"], split="fit", phases={"decode": {}}, reps=1)
    census = put("census", dict(rank=0, measurement=measurement, placement=dict(layout="uniform"),
                                checkpoint_manifest_sha256="f"*64))
    trials = put("trials", dict(census_sha256=census["sha256"], measurement=measurement,
                                rows=[dict(phase="decode", rep=0, order=[b["module"] for b in blocks])]))
    execution = put("order", dict(ranks=[dict(census=census, trials=trials)], manifest_sha256="f"*64))
    return dict(topology=topology, plan_inputs=plan, execution_order=execution)


_STAGE2_OVERLAP = "fit and gate measured token windows overlap.*"


@pytest.mark.parametrize(("case", "error"), [
    ("minimal", None),
    ("prefix", _STAGE2_OVERLAP + "gate phase 'decode', window 0, context_length=1 matches fit phase 'decode', window 0"),
    ("override", None), ("gate-only", None), ("dag-gate-override", None),
    ("dag-fit", _STAGE2_OVERLAP + "gate phase 'decode', window 0, context_length=1"),
    ("dag-gate", _STAGE2_OVERLAP + "fit phase 'decode', window 0, context_length=1"),
    ("long-prefix", _STAGE2_OVERLAP + "window 0, context_length=4"),
    ("cross-phase", _STAGE2_OVERLAP + "gate phase 'other'.*matches fit phase 'decode'"),
    ("slice-vs-row", _STAGE2_OVERLAP + "fit phase 'decode', window 0, context_length=4 matches gate full row window 0"),
    ("unknown-opposite", None),
    ("full-row", "fit and gate token windows overlap"),
    ("window-oob", "invalid phase coordinates"),
    ("window-bool", "invalid phase coordinates"),
    ("length-oob", "invalid phase coordinates"),
    ("length-bool", "invalid phase coordinates"),
    ("empty-windows", "invalid phase coordinates"),
    ("within-split", "ordered phase coordinates differ"),
    ("shapes", "phase coordinates differ"),
    ("pins", "different fit_ids or gate_ids pins"),
    ("tampered", "SHA-256 mismatch"),
])
def test_stage2_jobs_check_token_windows_before_writing(tmp_path, campaign_checkout, put, case, error):
    bf, fp = BF + "_R1024", FP8 + "_R1024"
    order = "abcde"
    blocks = [dict(module=m, members=[m], group_name="dense", candidate_formats=[(bf, bf), (fp, fp)]) for m in order]
    config = put("config.json", dict(architectures=[QWEN4_ARCH]))
    pins = _placement_trace(put, blocks, model=str(tmp_path), shared_files={},
                            architectures=[QWEN4_ARCH], config_sha256=config["sha256"])

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()

    def arm(name, layout, formats):
        placement = dict(layout=layout)
        if layout != "uniform":
            placement["execution_order"] = pins["execution_order"]
        return dict(checkpoint=str(checkpoint), placement=placement,
                    assignment=put(name, dict(zip(order, formats, strict=True))))

    arms = dict(fit=arm("fit", "blocked", [fp, fp, bf, fp, bf]),
                gate=arm("gate", "alternating", [fp, bf, fp, bf, fp]))
    if case in ("dag-fit", "minimal"):
        arms = dict(fit=arm("uniform", "uniform", [bf] * len(order)))
    elif case in ("gate-only", "dag-gate-override", "dag-gate"):
        del arms["fit"]

    fit = [[248045, 19, 20, 21] + [30] * 61, [41] * 65]
    gate = [[248045, 19, 20, 21] + [31] * 61, [42] * 65, [1056] * 65]
    if case == "full-row":
        gate[0] = fit[0]
    if case == "slice-vs-row":
        gate = [row[:4] for row in gate]
    refs = {}
    for split, rows in (("fit", fit), ("gate", gate)):
        path = tmp_path / f"{split}.safetensors"
        save_file(dict(input_ids=torch.tensor(rows)), path)
        refs[f"{split}_ids"] = file_pin(path, base=tmp_path)

    def phases(window=0, length=1):
        return dict(decode=dict(windows=[window], context_length=length))

    common = {} if case == "minimal" else refs | dict(phases=phases())
    if case in ("override", "gate-only", "dag-gate-override", "shapes"):
        arms["gate"]["phases"] = phases(2, 2 if case == "shapes" else 1)
    if case == "long-prefix":
        common["phases"] = phases(length=4)
    if case == "cross-phase":
        common["phases"]["other"] = phases(1)["decode"]
        arms["gate"]["phases"] = phases(2) | dict(other=phases()["decode"])
    if case in ("slice-vs-row", "unknown-opposite"):
        del common["phases"], arms["gate"]
        arms = dict(fit=arm("uniform", "uniform", [bf] * len(order)) | dict(phases=phases(length=4)))
    if case in ("window-oob", "window-bool", "length-oob", "length-bool", "empty-windows"):
        arms["gate"]["phases"] = {
            "window-oob": phases(3), "window-bool": phases(True),
            "length-oob": phases(length=66), "length-bool": phases(length=True),
            "empty-windows": dict(decode=dict(windows=[], context_length=1)),
        }[case]
    if case == "within-split":
        arms["uniform"] = arm("uniform", "uniform", [bf] * len(order)) | dict(phases=phases(1))
        arms["gate"]["phases"] = phases(2)
    if case == "pins":
        arms["gate"]["fit_ids"] = refs["gate_ids"]
    if case == "tampered":
        common["gate_ids"] = dict(refs["gate_ids"], sha256="0" * 64)

    spec = dict(stage="stage2", topology=pins["topology"], plan_inputs=pins["plan_inputs"], image=QWEN4_IMAGE,
                work_dir=str(tmp_path / "work"), measurement=common)
    kwargs = {}
    if case.startswith("dag-"):
        kwargs["stage2_arm"], = arms.items()
    else:
        spec["arms"] = arms
    out = tmp_path / "jobs"
    if error:
        with pytest.raises(ValueError, match=error):
            jobs(spec, tmp_path, out, out, **kwargs)
        assert not list(out.glob("*.json"))
    else:
        jobs(spec, tmp_path, out, out, **kwargs)
        rows = campaign_json((out / "jobs.json").read_bytes())
        assert {row["name"] for row in rows} == {f"stage2-{name}" for name in arms}
        for row in rows:
            arm_doc = read_pin(out, row["spec"])
            if common:
                assert arm_doc["phases"] == arms[arm_doc["arm"]].get("phases", common.get("phases"))


def test_stage2_hybrid_coverage_in_measured_order(tmp_path, put):
    """One worker. The 232 blocks have 12 structural edges and three single occurrences."""
    from prismaquant.commingling_receipt import ComminglingReceipt, verify_coverage
    from prismaquant.pact_campaign_io import placement_feasible, placement_layout
    from prismaquant.pact_campaign_jobs import plan_placements
    from tests.pact_v2_fixtures import price, register

    experts, ple, linear = "mlp.experts", "ple.kv_proj", "linear_attn.in_proj_qkvz"
    groups = []
    for layer in range(46):
        if layer == 1:
            groups.append(ple)
        groups.extend(["self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj"] if layer % 4 == 3
                      else [linear, "linear_attn.out_proj", "mlp.shared_expert.gate_up_proj"])
        groups.extend(["mlp.shared_expert.down_proj", experts])
    groups.append("lm_head")
    order = [f"block.{i}" for i in range(len(groups))]
    formats = {f: f + "_R1024" for f in (BF, FP8, FP4)}
    blocks = [dict(module=m, members=[m], group_name=g, candidate_formats=[(v, v) for v in formats.values()])
              for m, g in zip(order, groups, strict=True)]
    spec = _placement_trace(put, blocks)
    edges = [f"{a}->{b}" for a, b in zip(groups, groups[1:])]
    rare = {f"{experts}->{ple}", f"{ple}->{linear}", f"{experts}->lm_head"}
    assert len(edges) == 231 and len(set(edges)) == 12
    assert {e for e, n in Counter(edges).items() if n == 1} == rare
    pair = [formats[BF], formats[FP8]]
    partial = dict(cut=dict(layout="blocked", pattern=pair, run_length=116),
                   gate=dict(layout="alternating", pattern=pair, run_length=1))
    with pytest.raises(ValueError, match="missing 23/24") as exc:
        plan_placements(spec | dict(arms=partial), tmp_path, tmp_path/"partial")
    assert all(str((edge, a, b)) in str(exc.value) for edge in rare for a, b in ((BF, FP8), (FP8, BF)))
    assert not (tmp_path/"partial").exists()

    out = tmp_path/"placements"
    plan_placements(spec | dict(synthesize=dict(
        fp8=dict(families=[FP8, BF], min_arms=5),
        blackwell=dict(families=list(formats), min_edge_arms=2))), tmp_path, out)
    arms = campaign_json((out/"placements.json").read_bytes())
    for name, active, size, minimum in (("fp8", [BF, FP8], 5, 1), ("blackwell", list(formats), 12, 2)):
        paths, covered = {}, Counter()
        for label, arm in arms.items():
            if label.startswith(name + "-"):
                assignment = read_pin(out, arm["assignment"])
                path = tuple(assignment[m].split("_R")[0] for m in order)
                paths[label] = path
                layout = "alternating" if label == name + "-gate" else "blocked"
                assert placement_layout(path) == arm["placement"]["layout"] == layout
                if layout == "blocked":
                    pairs = list(zip(edges, path, path[1:]))
                    repeat, = [e for e, a, b in pairs if a == b]
                    assert repeat not in rare
                    covered.update({(e, a, b) for e, a, b in pairs if a != b})
        assert len(set(paths.values())) == len(paths) == size + 1
        counts = Counter(paths[name + "-gate"])
        assert placement_feasible([set(active)] * len(order), counts=counts)
        assert all(Counter(path) == counts for path in paths.values())
        required = {(e, a, b) for e in set(edges) for a in active for b in active if a != b}
        assert covered.keys() == required and min(covered.values()) >= minimum
        if name == "blackwell":
            assert all(covered[key] == 2 for key in required if key[0] in rare)

        doc = receipt_fixture(tmp_path)
        for family in active:
            register(doc, family, op_row(family, "module", ["module"], [1024]))
        reachable = {}
        for phase in doc["scope"]["phases"]:
            lanes = {f: tuple(doc["scope"]["operators"][f]["launches"][phase]) for f in active}
            reachable[phase] = [(e, lanes[a], lanes[b]) for e, a, b in required]
            doc["boundary_rows"].extend(dict(phase=phase, edge=e, left=list(lanes[a]), right=list(lanes[b]),
                                              price=price(10)) for e, a, b in covered)
        receipt = ComminglingReceipt.parse(doc, directory=tmp_path, expected_scope=doc["scope"])
        assert verify_coverage(receipt, reachable_edges=reachable, reachable_sites=[], reachable_active_sets=[],
                               required_phases=reachable).status == "complete"


def test_stage2_requires_a_single_matched_count_vector(tmp_path, put):
    from prismaquant.pact_campaign_jobs import plan_placements

    blocks = [dict(module=m, group_name=m, members=[m], candidate_formats=[(f, f) for f in (BF + "_R1024", FP8 + "_R1024")])
              for m in "xyz"]
    spec = _placement_trace(put, blocks)
    # The two directions at x->y require ABB and BAA. They have different counts.
    with pytest.raises(ValueError, match="no matched blocked coverage.*x->y"):
        plan_placements(spec | dict(synthesize=dict(mix=dict(families=[BF, FP8]))), tmp_path, tmp_path/"out")
    assert not (tmp_path/"out").exists()


@pytest.mark.parametrize(("case", "error"), [
    ("valid", None),
    ("mixed-roles", "assignment outside qkv"),
    ("mixed-families", "layout differs from the selected families"),
    ("out-of-menu", "assignment outside qkv"),
    ("missing-placement", "missing Stage 2 placement"),
])
def test_stage2_uniform_jobs_require_valid_placement(tmp_path, campaign_checkout, put, case, error):
    from prismaquant.pact_campaign_jobs import jobs

    bf16, fp8 = BF + "_R1024", FP8 + "_R1024"
    menu = [(fmt, fmt) for fmt in (bf16, fp8)]
    topology = put("topology", dict(blocks=[
        dict(module="qkv", members=["q", "k"], candidate_formats=menu),
        dict(module="proj", members=["p"], candidate_formats=menu),
    ], fixed_wire_manifest={}))
    config = put("config.json", dict(architectures=[QWEN4_ARCH]))
    plan = put("plan", dict(model=str(tmp_path), topology_sha256=topology["sha256"], shared_files={},
                            tensor_parallel=1, architectures=[QWEN4_ARCH], config_sha256=config["sha256"]))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    formats = {
        "valid": [bf16] * 3, "mixed-roles": [bf16, fp8, bf16], "mixed-families": [bf16, bf16, fp8],
        "out-of-menu": [BF + "_R3072"] * 3, "missing-placement": [bf16] * 3,
    }[case]
    arm = dict(checkpoint=str(checkpoint), assignment=put("assignment", dict(zip(("q", "k", "p"), formats, strict=True))))
    if case != "missing-placement":
        arm["placement"] = {"layout": "uniform"}
    spec = dict(stage="stage2", topology=topology, plan_inputs=plan, measurement={}, image=QWEN4_IMAGE,
                arms={"arm": arm}, work_dir=str(tmp_path / "work"))
    out = tmp_path / "jobs"
    if error:
        with pytest.raises(ValueError, match=error):
            jobs(spec, tmp_path, out, out)
        assert not (out / "jobs.json").exists()
    else:
        jobs(spec, tmp_path, out, out)
        row, = campaign_json((out / "jobs.json").read_bytes())
        assert row["name"] == "stage2-arm"


def test_source_scales_use_qwen_donor_names_and_both_routed_groups():
    from tools.pact_runtime_scales import operative_scales
    prefix = "model.language_model.layers.2."
    units = {n:dict(tensor=prefix+n+".weight", group=g) for n,g in
             (("gate","w13"),("up","w13"),("down","w2"))}
    plan = dict(source_keys={"a":prefix+"a.weight"},expert_units=units,stacks={"experts":{}})
    donor = {prefix+n+".input_global_scale":torch.tensor(v) for n,v in zip(("a","gate","up","down"),(2.,4.,2.,8.))}
    for module, names, expected in (("gdn", ["a"], {"a":2.}), ("experts", list(units), {"up":2.,"gate":2.,"down":8.})):
        assert source_activation_scales(plan, dict(module=module,members=names), donor, "cpu", campaign={"image":"fixture"}) == expected
    static = dict(contract="e2m1_group16_ue4m3_static", roles=[{"wire":"unchanged"}])
    assert operative_scales(static | dict(input_global_scale=1.)) != operative_scales(static | dict(input_global_scale=2.))
    roles = [dict(group=g, input_global_scale=v) for g,v in (("w13",4.),("w13",2.),("w2",8.))]
    assert operative_scales(static | dict(source_layout="packed", source_roles=roles)) == {"w13":2., "w2":8.}


def test_readonly_inventory_precedes_first_header_read(tmp_path):
    from prismaquant.pact_campaign_io import loader_inventory
    (tmp_path/"model.safetensors").write_bytes(b"malformed writable weights")
    (tmp_path/"config.json").write_text("{}")
    with pytest.raises(ValueError, match="read-only mount"):
        loader_inventory(tmp_path, readonly=True)


def test_native_loader_scopes_unplanned_replica_on_failure(tmp_path, monkeypatch):
    import prismaquant.pact_campaign_wire as producer
    from prismaquant import memory_management, streaming_model
    from prismaquant.pact_campaign_probe import native_teacher

    model = tmp_path / "model"
    model.mkdir()
    save_file({"head":torch.ones(1)}, model/"model.safetensors")
    write(model, "config.json", codec.encoded(dict(model_type="lfm2_moe", architectures=["Lfm2MoeForCausalLM"])))
    cgroup = tmp_path / "cgroup"
    (cgroup / "job").mkdir(parents=True)
    (cgroup / "job" / "memory.max").write_text(str(64 * 1024**3))
    membership = tmp_path / "proc-cgroup"
    membership.write_text("0::/job\n")
    real_guard = memory_management.CaptureMemoryGuard
    monkeypatch.setattr(memory_management, "CaptureMemoryGuard",
                        lambda dev, *a, **kw: real_guard(dev, *a, cgroup_root=cgroup, membership=membership, **kw))
    monkeypatch.setenv("PRISMAQUANT_NGRAM_DIR", "/unplanned-replica")
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.setattr(producer, "campaign_source", lambda *args, **_: {"files":{}})
    class LoadStopped(Exception):
        pass
    def observe(*args, **kwargs):
        assert "PRISMAQUANT_NGRAM_DIR" not in os.environ
        assert callable(kwargs["resource_check"])
        raise LoadStopped
    monkeypatch.setattr(streaming_model, "load_resident_source_model", observe)
    with pytest.raises(LoadStopped):
        native_teacher(dict(model=str(model),shared_files={}), {}, tmp_path, tmp_path / "out", device="cpu")
    assert os.environ["PRISMAQUANT_NGRAM_DIR"] == "/unplanned-replica"


@pytest.mark.parametrize("change", ["omit", "coordinates", "rank", "launch", "receipt", "gate", "manifest", "count"])
def test_promotion_checks_the_measured_workload_even_with_kl_dispatches(change):
    ops = [{"dense":"op"}, {"dense":"rank1/op"}]
    expected = {"p":dict(coordinates=dict(windows=[1,0],context_length=2),
                         ranks=[{op["dense"]:["symbol","decoder","contract","chip"]} for op in ops])}
    dispatch = dict(gate_ids_sha256="g",manifest_sha256="m",frames_sha256="f",phases=deepcopy(expected))
    arm = dict(manifest={"sha256":"m"},workload_dispatch=dispatch)
    receipt = dict(native_dispatches=6, workload_dispatch_sha256=codec.sha256(dispatch))
    verify_workload_dispatch(receipt, arm, "g", expected, ops, 2, frames_sha256="f")
    sample = dispatch["phases"]["p"]
    dispatch.update({"omit": {"phases": {}}, "gate": {"gate_ids_sha256": "h"},
                     "manifest": {"manifest_sha256": "n"}}.get(change, {}))
    if change == "coordinates":
        sample["coordinates"]["windows"].reverse()
    elif change == "rank":
        sample["ranks"].reverse()
    elif change == "launch":
        sample["ranks"][1]["rank1/op"][0] = "other"
    receipt.update(native_dispatches=4 if change == "count" else 6,
                   workload_dispatch_sha256="wrong" if change == "receipt" else codec.sha256(dispatch))
    with pytest.raises(ValueError,match="workload coverage"):
        verify_workload_dispatch(receipt, arm, "g", expected, ops, 2, frames_sha256="f")


def test_mixed_b2_uses_only_the_static_candidate_maximum():
    from prismaquant.joint_served_activation import FORMAT_MAXIMA_KEY
    from tests.priced_model_screen import bind_priced_model_screen

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(16, 16, bias=False)
            self.proj.weight = torch.nn.Parameter(torch.eye(16), requires_grad=False)

        def forward(self, input_ids, use_cache):
            x = 4 * torch.nn.functional.one_hot(input_ids, 16) + torch.arange(16) / 17
            return SimpleNamespace(logits=self.proj(x))

    bind_priced_model_screen()
    model = Teacher()
    bf16 = "PQ_BF16_R1024"
    dynamic = "PQ_FP8_R1024@e4m3_per_row_unfloored_t2"
    static = "PQ_FP4_R896"

    def prices(formats, maxima, structures=None):
        return measure_full_model(model, torch.tensor([[0, 1], [2, 3]]), {"proj": model.proj}, None, None,
                          {("proj", fmt): model.proj.weight for fmt in formats}, formats, maxima, 2, 5774,
                          structures=structures)[0]

    reference = prices([dynamic], {})
    mixed = prices([bf16, dynamic, static], {"proj": 2.})
    assert mixed["proj", bf16] == 0.
    assert mixed["proj", dynamic] == reference["proj", dynamic] > 0.
    assert mixed["proj", static] > 0.
    other = "PQ_FP4_R768"
    maxima = {FORMAT_MAXIMA_KEY: {static: {"proj": 2.}, other: {"proj": 5.}}}
    scoped = prices([static, other], maxima)
    assert scoped == prices([static], {"proj": 2.}) | prices([other], {"proj": 5.})
    assert scoped["proj", static] != scoped["proj", other]
    full = FP4 + "_R1024"
    t2 = "@e2m1_group16_ue4m3_dynamic_t2"
    for structure in ("dense", "routed_moe"):
        costs = prices([static, full, static + t2, full + t2], {"proj": 2.}, {"proj": structure})
        assert costs["proj", full] == costs["proj", static] > 0
        assert costs["proj", full + t2] == costs["proj", static + t2] > 0
        assert costs["proj", static] != costs["proj", static + t2]
        for fmt in (static, static + t2):
            assert costs["proj", fmt] == prices([fmt], {"proj": 2.}, {"proj": structure})["proj", fmt]


def test_b2_row_tiles_share_activation_matmuls(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode
    from prismaquant import pact_campaign_probe as probe, perturbed_x_cache
    from prismaquant.format_registry import get_format
    from tests.priced_model_screen import bind_priced_model_screen

    bind_priced_model_screen()
    formats = [BF + "_R1024", FP8 + "_R1024@e4m3_per_row_unfloored_t2",
               FP8 + "_R1088@e4m3_per_row_unfloored_t2", FP4 + "_R896@e2m1_group16_ue4m3_dynamic_t2",
               STATIC_NVFP4]
    generator = torch.Generator().manual_seed(51)
    x = torch.randn(4, 16, generator=generator).bfloat16()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        proj = torch.nn.Linear(16, 11, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    renders = {("p", fmt): torch.randn(11, 16, generator=generator).bfloat16() for fmt in formats}
    g = torch.randn(4, 11, generator=generator).bfloat16()
    def teacher(input_ids, **_):
        return SimpleNamespace(logits=proj(x[input_ids]))
    monkeypatch.setattr("prismaquant.kl_fisher.fisher_probe_logit_gradients",
                        lambda logits, *, seeds, **kw: (g.reshape(logits.shape).clone() for _ in seeds))
    maxima = {"p": 1.5}
    qdq = perturbed_x_cache._activation_qdq
    reference = {}
    for fmt in formats:
        spec, rendered = get_format(fmt), renders["p", fmt].float()
        delta = (rendered - proj.weight.float()).bfloat16().float()
        dx = qdq(x, spec, maxima if spec.static_activation_contract else {}, "p", fp32=True).float() - x.float()
        gw, ga = g.float().T @ x.float(), g.float().T @ dx
        reference["p", fmt] = float(((gw * delta).sum() + (ga * rendered).sum()).double().square() / 2)

    calls = Mock(wraps=qdq)
    monkeypatch.setattr(perturbed_x_cache, "_activation_qdq", calls)
    args = (teacher, torch.arange(4).reshape(1, 4), {"p": proj}, None, None, renders, formats, maxima, 1, 21)
    assert measure_full_model(*args)[0] == reference
    calls.reset_mock()
    monkeypatch.setattr(probe, "STAGE1_TILE_ELEMENTS", 48)
    matmuls = []
    class Matmuls(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.mm.default and args[1].shape == (4, 16):
                matmuls.append(args[0].shape[0])
            return func(*args, **(kwargs or {}))
    with Matmuls():
        values, counts = measure_full_model(*args)
    assert values == pytest.approx(reference, rel=1e-5) and counts == {"p": 1}
    assert [call.args[1].name for call in calls.call_args_list] == [formats[i] for i in (1, 3, 4)]
    assert Counter(matmuls) == {3: 12, 2: 4}  # One W and three distinct A products per tile.


def test_b2_logit_cotangents_equal_autograd_of_each_probe_scalar():
    from prismaquant.kl_fisher import fisher_probe_scalar

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5925)
        head = torch.nn.Linear(3, 5, bias=False).requires_grad_(False)
    ids = torch.tensor([[0, 1], [2, 0]])
    def teacher(input_ids, **_):
        return SimpleNamespace(logits=head(torch.nn.functional.one_hot(input_ids, 3).float()))

    windows = list(full_model_windows(teacher, ids, {"head": head}, [], 4, 7000))
    for row, [(names, x, _, g)] in enumerate(windows):
        logits = head(x).requires_grad_()
        expected = torch.stack([torch.autograd.grad(fisher_probe_scalar(
            logits, seed=seed, token_scope="all", distribution="rademacher", global_row_offset=row,
            token_count_override=ids.numel()), logits)[0] for seed in range(7000, 7004)])
        # The head's pullback is the identity, so a shared seed buffer would repeat one probe.
        assert names == ("head",) and torch.equal(g, expected.squeeze(1)) and not torch.equal(g[0], g[1])


def test_b2_source_dtype_delta_rounds_like_the_fp32_round_trip():
    finite = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    finite = finite[finite.isfinite()]  # Both signed zeros, subnormals and every exponent gap.
    generator = torch.Generator().manual_seed(5925)
    for _ in range(4):
        source = finite[torch.randperm(finite.numel(), generator=generator)]
        fused = torch.sub(finite, source, out=torch.empty(finite.shape))
        reference = (finite.float() - source.float()).to(torch.bfloat16).float()
        assert torch.equal(fused.view(torch.int32), reference.view(torch.int32))


@pytest.mark.parametrize("probes", [1, 3])
@pytest.mark.parametrize("tile", [None, 48, 16])
def test_b2_unit_scores_do_not_depend_on_wave_mates(monkeypatch, probes, tile):
    from torch.utils._python_dispatch import TorchDispatchMode
    from prismaquant import pact_campaign_probe as probe
    from tests.priced_model_screen import bind_priced_model_screen

    bind_priced_model_screen()
    if tile is not None:
        monkeypatch.setattr(probe, "STAGE1_TILE_ELEMENTS", tile)  # 16 also splits the probes.
    formats = [BF + "_R1024", FP8 + "_R1024@e4m3_per_row_unfloored_t2", FP8 + "_R1088@e4m3_per_row_unfloored_t2",
               FP4 + "_R896@e2m1_group16_ue4m3_dynamic_t2", STATIC_NVFP4]
    generator = torch.Generator().manual_seed(5925)
    x = torch.randn(12, 16, generator=generator).bfloat16()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5925)
        dense = {n: torch.nn.Linear(16, 11, bias=False, dtype=torch.bfloat16).requires_grad_(False) for n in "pq"}
    renders = {(n, f): torch.randn(11, 16, generator=generator).bfloat16() for n in dense for f in formats}
    def teacher(input_ids, **_):
        return SimpleNamespace(logits=sum(m(x[input_ids]) for m in dense.values()))

    def wave(menu):
        signatures = set()
        class Trace(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                signatures.add((func, tuple((a.dtype, tuple(a.shape), a.stride()) for a in args
                                            if isinstance(a, torch.Tensor))))
                return func(*args, **(kwargs or {}))
        with Trace():
            scores = measure_full_model(teacher, torch.arange(12).reshape(2, 6), dense, None, None,
                                {k: r for k, r in renders.items() if k[1] in menu}, menu,
                                {"p": 1.5, "q": 2.5}, probes, 21)[0]
        return scores, signatures

    wave(formats)  # Build one-time caches, such as a format's code table, before the traced waves.
    packed, packed_ops = wave(formats)
    alone = [wave([fmt]) for fmt in formats]
    assert packed == {k: v for scores, _ in alone for k, v in scores.items()}
    assert len(packed) == 10 and min(packed.values()) > 0
    for first, second in ((formats[:2], formats[2:]), (formats[::2], formats[1::2]), (formats[::-1], [])):
        assert packed == wave(first)[0] | (wave(second)[0] if second else {})
    # No operation in a packed wave has a shape that the formats alone lack.
    assert packed_ops == set().union(*(ops for _, ops in alone))


def test_b2_delta_tile_keeps_each_render_layout():
    from torch.utils._python_dispatch import TorchDispatchMode
    from prismaquant.pact_campaign_probe import _projection_scores

    generator = torch.Generator().manual_seed(5933)
    weight = torch.randn(11, 16, generator=generator).bfloat16()
    renders = {("p", f): torch.randn(16, 11, generator=generator).bfloat16().T for f in "wa"}  # Column-major.
    rows = torch.randn(5, 16, generator=generator).bfloat16().float()
    dx, g = torch.randn(5, 16, generator=generator), torch.randn(3, 5, 11, generator=generator)

    def products(score):
        layouts = []
        class Layouts(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.mm.default:
                    layouts.append(args[1].stride())
                return func(*args, **(kwargs or {}))
        with Layouts():
            return score(), layouts

    def reference():  # The FP32 round trip at ab7348b7d8 keeps the render's layout.
        expected = {}
        for fmt in "wa":
            rendered = renders["p", fmt].float()
            dw = (rendered - weight.float()).to(weight.dtype).float()
            expected[fmt] = g.reshape(3, -1) @ (rows @ dw.T).reshape(-1)
            if fmt == "a":
                expected[fmt] = expected[fmt] + g.reshape(3, -1) @ (dx @ rendered.T).reshape(-1)
        return expected

    scores, layouts = products(lambda: _projection_scores("p", weight, g, rows, rows, renders,
                                                          {None: (None, ["w"]), "k": (None, ["a"])}, {},
                                                          deltas={"k": dx}))
    expected, reference_layouts = products(reference)
    assert layouts == reference_layouts == [(11, 1)] * 3
    assert all(torch.equal(scores[fmt], expected[fmt]) for fmt in "wa")


def test_b2_shares_only_identical_inputs_and_activation_scales(monkeypatch):
    from prismaquant import perturbed_x_cache
    from prismaquant.kl_fisher import fisher_probe_scalar
    from tests.priced_model_screen import bind_priced_model_screen

    bind_priced_model_screen()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5919)
        dense = {n: torch.nn.Linear(16, 16, bias=False).requires_grad_(False) for n in ("a", "b", "c")}
    ids = torch.tensor([[1, 2, 3]])
    x = torch.nn.functional.one_hot(ids, 16).float() + torch.arange(16) / 11
    dynamic = FP8 + "_R1024@e4m3_per_row_unfloored_t2"
    formats, maxima = (dynamic, STATIC_NVFP4), {"a": 2., "b": 2., "c": 5.}
    renders = {(n, f): mod.weight * 0.875 for n, mod in dense.items() for f in formats}
    def teacher(**_):
        return SimpleNamespace(logits=sum(mod(x) for mod in dense.values()))

    from prismaquant.format_registry import get_format
    qdq = perturbed_x_cache._activation_qdq
    logits = teacher().logits.requires_grad_()
    expected = {}
    for n, mod in dense.items():
        for fmt in formats:
            spec = get_format(fmt)
            dx = qdq(x, spec, maxima if spec.static_activation_contract else {}, n, fp32=True) - x
            perturbation = x @ (renders[n, fmt] - mod.weight).T + dx @ renders[n, fmt].T
            values = []
            for seed in range(9, 12):
                scalar = fisher_probe_scalar(logits, seed=seed, token_scope="all", distribution="rademacher",
                                             global_row_offset=0, token_count_override=ids.numel())
                grad, = torch.autograd.grad(scalar, logits)
                values.append((grad * perturbation).sum().item())
            expected[n, fmt] = sum(z * z for z in values) / 6
    calls = Mock(wraps=qdq)
    monkeypatch.setattr(perturbed_x_cache, "_activation_qdq", calls)
    scores, seen = measure_full_model(teacher, ids, dense, None, None, renders, formats, maxima, 3, 9)
    assert scores == pytest.approx(expected, rel=2e-5, abs=1e-12)
    assert seen == dict.fromkeys(dense, 1)
    assert [c.args[1].name for c in calls.call_args_list] == [dynamic, STATIC_NVFP4, STATIC_NVFP4]


def test_b2_tiles_reduce_weight_and_activation_separately_in_fp32(monkeypatch):
    from prismaquant import pact_campaign_probe as probe, perturbed_x_cache

    monkeypatch.setattr(probe, "STAGE1_TILE_ELEMENTS", 1)
    monkeypatch.setattr(perturbed_x_cache, "_activation_qdq", lambda x, *args, **kw: torch.zeros_like(x))
    rows = torch.ones(1, 1)
    grad = torch.tensor([[2**24, 1]], dtype=torch.float32)
    def score(source, rendered, key):
        return probe._projection_scores("p", torch.tensor(source).float().view(2, 1), grad, rows, rows,
            {("p", "fmt"): torch.tensor(rendered).float().view(2, 1)},
            {key: (SimpleNamespace(static_activation_contract=None), ["fmt"])}, {})["fmt"]
    weight = score([0, 0], [1, 1], None)
    assert weight.dtype == torch.float32 and weight.item() == 2**24
    # W rounds to 2**24. A is -2**24. Combining W+A within each tile would leave 1.
    assert score([0, -1], [1, 0], "dynamic").item() == 0


@pytest.mark.parametrize("case", ["static-unavailable", "static-registered", "dynamic"])
def test_stage1_binds_registered_quantizer_before_calibration(tmp_path, monkeypatch, case):
    from prismaquant import nvfp4_activation_contract as owner
    from prismaquant import pact_campaign_probe as probe

    static = "PQ_FP4_R1024"
    dynamic = static + "@e2m1_group16_ue4m3_dynamic_t2"
    fmt = dynamic if case == "dynamic" else static
    block = dict(module="q", members=["q"], candidate_formats=[["choice", fmt]])
    topo = write(tmp_path, "topo", codec.encoded(dict(blocks=[block])))
    plan = write(tmp_path, "plan", codec.encoded(dict(lane="pqx", stacks={}, fixed_members={}, topology_sha256=topo["sha256"])))
    spec = dict(block="q", start=0, end=1, plan_inputs=plan, topology=topo, fit_ids={"path":"ids"})
    # The activation probe binds its quantizer after wire intake. These catalog rates have no PQX trellis file.
    from prismaquant import pact_campaign_wire
    spec["wire_shard"] = {"path": "wire"}
    monkeypatch.setattr(pact_campaign_wire, "stage1_wire_catalog", lambda *a, **kw: (tmp_path, {fmt: {"q": {}}}))
    calls = []
    def register(*, require, context):
        assert require
        calls.append(context)
        if case == "static-unavailable":
            raise owner.ServedQuantizerUnboundError("operator unavailable")
        return owner.ServedQuantizerIdentity(backend=owner.SERVED_QUANTIZER_BACKEND_REGISTERED_OP)

    class CalibrationOpened(Exception):
        pass

    def open_ids(*args):
        raise CalibrationOpened()

    monkeypatch.setattr(owner, "bind_served_quantizer_identity", register)
    monkeypatch.setattr(probe, "read_tensors", open_ids)
    with pytest.raises(owner.ServedQuantizerUnboundError if case == "static-unavailable" else CalibrationOpened):
        probe.stage1(spec, tmp_path, tmp_path)
    assert len(calls) == int(case != "dynamic")


def registered_quantizer():
    from prismaquant import nvfp4_activation_contract as owner
    from prismaquant.container_runtime_identity import image_content_sha256
    image_digest = image_content_sha256({"Os": "linux", "Architecture": "arm64", "Config": {},
                                         "RootFS": {"Type": "layers", "Layers": ["sha256:" + "c" * 64]}})
    return owner.ServedQuantizerIdentity(
        backend=owner.SERVED_QUANTIZER_BACKEND_REGISTERED_OP, op=owner.SERVED_QUANTIZER_OP,
        platform="gb10", torch="2.14", torch_git="1" * 40, vllm="test",
        image_content_sha256=image_digest, dequant_kernel=owner.SERVED_QUANTIZER_DEQUANT_KERNEL).as_record()


def test_static_cost_shards_require_one_registered_build(tmp_path):
    from prismaquant import nvfp4_activation_contract as owner
    static = "PQ_FP4_R896"
    dynamic = "PQ_FP4_R896@e2m1_group16_ue4m3_dynamic_t2"
    registered = registered_quantizer()
    receipt = SimpleNamespace(scope=SimpleNamespace(profile_sha256="a"*64, checkpoint_sha256="b"*64,
        routing_trace_sha256=None), evidence={"fit_ids":SimpleNamespace(sha256="d"*64)})

    def shard(label, fmt, record):
        doc = dict(plan_inputs_sha256="a"*64, weights_sha256="b"*64, routing_traces_sha256=None,
                   fit_ids_sha256="d"*64, total_seqs=2, k_probes=1, seed_base=42, seq_len=2,
                   token_scope="all", gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher", temperature=1.,
                   components=["W","A","WA"], per_unit={label:{fmt:{"b2":2.}}}, served_quantizer=record)
        return write(tmp_path, label, codec.encoded(doc))

    inputs = [shard("attention", static, registered), shard("gate", dynamic, None)]
    costs = cost_table({"sensitivity":inputs}, tmp_path, receipt)
    assert costs["attention"][static]["b2"] == costs["gate"][dynamic]["b2"] == 2.
    for label, record, prior, refusal in (
        ("absent", None, inputs, "registered served quantizer"),
        ("screen", dict(registered, backend=owner.SERVED_QUANTIZER_BACKEND_MODEL), inputs, "registered served quantizer"),
        ("other_image", dict(registered, image_content_sha256="e"*64), inputs, "different served quantizers"),
        ("missing_kernel", {k: v for k, v in registered.items() if k != "dequant_kernel"}, [], "kernel"),
        ("other_kernel", dict(registered, dequant_kernel="a different kernel"), [], "kernel"),
        *((f"digest-{i}", dict(registered, image_content_sha256=value), [], "image_content_sha256")
          for i, value in enumerate(("not-a-digest", " ", "g"*64))),
    ):
        with pytest.raises(ValueError, match=refusal):
            cost_table({"sensitivity": prior + [shard(label, static, record)]}, tmp_path, receipt)


def test_served_manifest_outlives_the_container_path(tmp_path):
    from tools.pact_runtime_measure import measurement_manifest
    from prismaquant.pact_campaign_io import pinned_bytes
    raw = b'{ "modules": {} }\n'
    ref = write(tmp_path/"checkpoint", "serving_manifest.json", raw)
    with pytest.raises(ValueError, match="SHA-256"):
        measurement_manifest(tmp_path/"checkpoint", "0"*64, tmp_path/"wrong")
    manifest, archived = measurement_manifest(tmp_path/"checkpoint", ref["sha256"], tmp_path/"arm")
    (tmp_path/"checkpoint"/ref["path"]).unlink()
    assert archived == ref and manifest == {"modules": {}}
    assert pinned_bytes(tmp_path/"arm", archived) == raw


@pytest.mark.parametrize("keyword", [False, True])
def test_moe_capture_and_isolation_preserve_bound_arguments(keyword):
    owner, shared = object(), object()
    ids, weights = torch.tensor([[1, 0]]), torch.tensor([[.75, .25]])
    x, shared_input = torch.tensor([1.]), torch.tensor([2.])
    probe = LiveProbe.__new__(LiveProbe)
    probe.torch, probe.mode, probe.stop_after = torch, "capture", None
    probe.cut, probe.hidden = False, None
    probe.inputs, probe.outputs, probe.handles = {}, {}, {}
    probe.routes = {"moe": (ids, weights)}

    def apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        assert layer is owner and shared_experts is shared
        return x + (topk_ids * topk_weights).sum() + shared_experts_input

    run = probe.wrap("moe", owner, apply)
    args = dict(topk_weights=1 - weights, topk_ids=1 - ids, shared_experts=shared, shared_experts_input=shared_input)
    result = run(owner, x, **args) if keyword else run(owner, x, *args.values())
    assert result.item() == 3.75
    shared_input.zero_()
    x.zero_()
    method, saved, kwargs = probe.inputs["moe"]
    assert torch.equal(method(*saved, **kwargs), result)


def test_physical_checkpoint_scales_match_dense_and_routed_groups(tmp_path):
    from tools.pact_runtime_scales import checkpoint_scales
    from prismaquant.nvfp4_activation_contract import payload_input_scale_key

    static = "e2m1_group16_ue4m3_static"
    roles = [dict(wire=name+".wire", group=g, input_global_scale=v) for name, g, v in
             (("gate", "w13", 4.), ("up", "w13", 2.), ("down", "w2", 8.))]
    modules = dict(dense=dict(source_module="qkv",contract=static,input_global_scale=2.),
                   moe=dict(contract=static,source_layout="packed",source_roles=roles))
    source = {"qkv.wire_bytes":2., **{r["wire"]:r["input_global_scale"] for r in roles}}
    for changed in (None, *source):
        tensors = {payload_input_scale_key(w):torch.tensor([1. if w == changed else v]) for w,v in source.items()}
        path = tmp_path / (str(changed) + ".safetensors")
        save_file(tensors, path)
        mapping = dict.fromkeys(tensors, path.name)
        with nullcontext() if changed is None else pytest.raises(ValueError, match="physical activation scales"):
            assert checkpoint_scales(tmp_path, mapping, modules) == {"dense":{"dense":2.}, "moe":{"w13":2., "w2":8.}}


def test_restricted_entry_points_require_spark_even_with_private_uts(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_io as io
    from prismaquant.pact_campaign_control import fill_control, served_weight_digest
    host_file = tmp_path/"host"
    monkeypatch.setattr(io, "SPARK_HOST_FILE", host_file)
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.setattr("socket.gethostname", lambda: "oci-7909")
    for host in (None, "dl380g10", "sparklina"):
        if host:
            host_file.write_text(host + "\n")
        if host == "sparklina":
            io.require_spark_host()
            continue
        for function, args in ((select, ({"fill_control":{}},tmp_path,tmp_path)),
                               (fill_control, ({},tmp_path,tmp_path,"selected",{})), (served_weight_digest, (tmp_path,))):
            with pytest.raises(ValueError, match="#5489"):
                function(*args)


def test_routed_scale_refuses_another_campaign_reply(monkeypatch):
    run = subprocess.run
    replies = []
    def deliver_first(command, **kwargs):
        if not replies:
            replies.append(run(command, **kwargs))
        return replies[0]
    monkeypatch.setattr(subprocess, "run", deliver_first)
    from prismaquant.pact_campaign_io import runtime_command

    def read(layer):
        inputs = dict(device="cpu", groups={"w13": [4., 2.], "w2": [8.]},
                      campaign=dict(image="fixture", plan_inputs={"sha256": codec.sha256({"layer": layer})}))
        return runtime_command(["-m", "tools.pact_runtime_scales"], inputs)

    assert read(2) == {"w13": 2., "w2": 8.}
    with pytest.raises(ValueError, match="different runtime request"):
        read(5)


@pytest.mark.parametrize("total,fixed", [(None, None), (401, 100), (399, 100)])
def test_stage3_bpp_requires_consistent_pinned_model_counts(total, fixed):
    from prismaquant.pact_campaign_report import _stage3_curve_point

    row = _stage3_curve_point(
        dict(point_id="x", loss=2, workload_ticks=3, wire_bytes=50, resident_by_rank=[50]),
        dict(loss_scale=2, ticks_per_ms=4), dict(total_unique_params=total, fixed_source_bytes_total=fixed,
            unquantizable_unique_params=fixed, quantizable_params=400, plan_quantizable_params=400), 0)
    assert (row["workload_latency_ms"], row["payload_bpp"]) == (.75, 1)
    assert row["whole_model_disk_bpp"] is row["whole_model_resident_bpp"] is None
    assert row["whole_model_disk_bpp_reason"] == ("inconsistent_model_accounting" if fixed else
                                                  "missing total_unique_params, total_disk_bytes")
    assert row["whole_model_resident_bpp_reason"] == ("inconsistent_model_accounting" if fixed else
                                                      "missing total_unique_params")


def test_stage3_marginal_loss_uses_best_loss_at_distinct_budget():
    from prismaquant.pact_campaign_report import _pareto_curve

    rows = [dict(point_id=name, wire_bytes=size, total_resident_bytes=size, loss_ticks=loss, workload_ticks=latency)
            for name, size, loss, latency in (("fast", 1, 9, 1), ("small", 1, 2, 2), ("large", 2, 1, 2))]
    assert [(p["point_id"], p["marginal_loss_per_gb"]) for p in _pareto_curve(rows, 1)] == [
        ("small", {"wire": None, "resident": None}), ("fast", {"wire": None, "resident": None}),
        ("large", {"wire": 10**9, "resident": 10**9})]


def test_stage3_budget_matches_each_rank():
    from prismaquant.pact_campaign_report import _matched_resident_budgets

    def frontier(*points):
        return dict(loss_scale=1, ticks_per_ms=1, pareto_curve=[
            dict(point_id=name, resident_by_rank=ranks, loss_ticks=loss, workload_ticks=1) for name, ranks, loss in points])

    source = frontier(("first", [50, 50], 4), ("second", [85, 20], 4))
    target = frontier(("balanced", [40, 40], 3), ("skewed", [80, 20], 1))
    assert [p["matched_point_id"] for p in _matched_resident_budgets(source, target)] == ["balanced", "skewed"]
    with pytest.raises(ValueError, match="rank counts differ"):
        _matched_resident_budgets(source, frontier(("single", [80], 1)))


def test_pact_campaign_main_binds_job_scratch_without_writing_cwd(tmp_path, monkeypatch, capsys):
    import os
    import socket
    import tempfile
    from prismaquant import pact_campaign
    from prismaquant.sensitivity_probe import _prismaquant_temp_parent

    readonly_cwd = tmp_path / "ro-workspace"
    readonly_cwd.mkdir()
    readonly_cwd.chmod(0o555)
    no_search_home = tmp_path / "home-0600"
    no_search_home.mkdir()
    no_search_home.chmod(0o600)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text("{}")
    deep_parent = tmp_path / ("campaign-long-prefix-" * 3)
    out_dir = deep_parent / "plan-stage"
    observed = {}
    scratch_keys = (
        "PRISMAQUANT_TMPDIR", "TMPDIR", "XDG_CACHE_HOME", "HF_HOME",
        "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "VLLM_CACHE_ROOT",
        "FLASHINFER_WORKSPACE_BASE",
    )
    primed_dir = tmp_path / "primed-before"
    primed_dir.mkdir()
    real_access = os.access
    try:
        monkeypatch.chdir(readonly_cwd)
        for key in (*scratch_keys, "VLLM_RPC_BASE_PATH"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("HOME", str(no_search_home))
        monkeypatch.setattr(tempfile, "tempdir", str(primed_dir))
        if os.geteuid() == 0:
            # Root ignores mode 0600 search bits; simulate an unprivileged write-only dir.
            monkeypatch.setattr(
                os,
                "access",
                lambda p, mode: (False if mode & os.X_OK else True)
                if Path(p) == no_search_home
                else real_access(p, mode),
            )

        def fake_plan(_spec, _base, staged):
            observed["temp_parent"] = _prismaquant_temp_parent()
            observed["gettempdir"] = Path(tempfile.gettempdir())
            with tempfile.NamedTemporaryFile() as handle:
                observed["named_temp"] = Path(handle.name)
            observed["env"] = {key: os.environ.get(key) for key in (*scratch_keys, "VLLM_RPC_BASE_PATH", "HOME")}
            (staged / "ok.txt").write_text("ok")

        monkeypatch.setattr(pact_campaign, "build_campaign_plan", fake_plan)
        pact_campaign.main(["plan", str(spec_path), str(out_dir)])

        assert (out_dir / "ok.txt").read_text() == "ok"
        assert list(readonly_cwd.iterdir()) == []
        assert list(out_dir.iterdir()) == [out_dir / "ok.txt"]
        assert observed["temp_parent"].is_relative_to(out_dir.parent)
        assert observed["gettempdir"] == observed["temp_parent"]
        assert observed["named_temp"].is_relative_to(out_dir.parent)
        assert observed["env"]["VLLM_RPC_BASE_PATH"] is None
        assert not observed["temp_parent"].exists()
        for key in (*scratch_keys, "HOME"):
            value = observed["env"][key]
            assert value is not None and Path(value).is_relative_to(out_dir.parent)
            assert not Path(value).exists()
        for key in (*scratch_keys, "VLLM_RPC_BASE_PATH"):
            assert key not in os.environ
        assert os.environ["HOME"] == str(no_search_home)
        assert tempfile.tempdir == str(primed_dir)
        with tempfile.NamedTemporaryFile() as after:
            assert Path(after.name).parent == primed_dir

        # vLLM serving stages (stage2/stage4) bind a short private AF_UNIX RPC dir under /tmp.
        rpc_observed = {}

        def fake_runtime(_argv, inputs):
            rpc_dir = Path(os.environ["VLLM_RPC_BASE_PATH"])
            rpc_path = rpc_dir / ("u" * 36)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.bind(str(rpc_path))
                rpc_observed["rpc_len"] = len(str(rpc_path).encode())
            rpc_path.unlink()
            rpc_observed["rpc_dir"] = rpc_dir
            (Path(inputs["output"]) / "served.txt").write_text("ok")

        monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
        monkeypatch.setattr(pact_campaign, "runtime_command", fake_runtime)
        pact_campaign.main(["stage2", str(spec_path), str(deep_parent / "stage2-uniform_bf16")])
        assert rpc_observed["rpc_len"] < 100
        assert not rpc_observed["rpc_dir"].exists()
        assert "VLLM_RPC_BASE_PATH" not in os.environ

        # Capture stages resolve runtime-scoped FLA_CONFIG_DIR under FLA_CACHE_MODE=strict without
        # masking stage errors on staging cleanup failures, while surfacing cleanup failures on success.
        import shutil as _shutil
        from prismaquant import fla_config_pin, pact_campaign_hessian
        fla_seen = {}
        leftovers = []

        def fake_capture_hessians(_spec, _base, _staged, *, final_output):
            fla_seen["dir"] = os.environ.get("FLA_CONFIG_DIR")
            raise ValueError("sentinel capture failure")

        monkeypatch.setenv("FLA_CACHE_MODE", "strict")
        monkeypatch.delenv("FLA_CONFIG_DIR", raising=False)
        monkeypatch.setattr(fla_config_pin, "installed_triton_version", lambda: "3.8.0")
        monkeypatch.setattr(pact_campaign_hessian, "capture_hessians", fake_capture_hessians)
        real_rmtree = _shutil.rmtree

        def failing_rmtree(path, *a, **kw):
            leftovers.append(Path(path))
            raise OSError(16, "Device or resource busy", str(path))

        monkeypatch.setattr(pact_campaign.shutil, "rmtree", failing_rmtree)
        with pytest.raises(SystemExit) as err:
            pact_campaign.main(["capture-hessians", str(spec_path), str(deep_parent / "ch-fail")])
        stderr = capsys.readouterr().err
        assert err.value.code == 2 and "sentinel capture failure" in stderr
        assert str(leftovers[-1]) in stderr
        assert Path(fla_seen["dir"]).name == "gb10-triton-3.8"
        assert "FLA_CONFIG_DIR" not in os.environ
        # Empty inherited FLA_CONFIG_DIR is restored verbatim; mismatched dir or unknown Triton minor fails closed.
        monkeypatch.setattr(pact_campaign.shutil, "rmtree", real_rmtree)
        monkeypatch.setenv("FLA_CONFIG_DIR", "")
        with pytest.raises(SystemExit) as err:
            pact_campaign.main(["capture-hessians", str(spec_path), str(deep_parent / "ch-empty-env")])
        assert err.value.code == 2 and os.environ.get("FLA_CONFIG_DIR") == ""
        monkeypatch.setenv("FLA_CONFIG_DIR", str(Path(fla_seen["dir"]).parent / "gb10"))
        with pytest.raises(SystemExit) as err:
            pact_campaign.main(["capture-hessians", str(spec_path), str(deep_parent / "ch-mismatch")])
        assert err.value.code == 2 and "does not match installed Triton" in capsys.readouterr().err
        monkeypatch.delenv("FLA_CONFIG_DIR")
        monkeypatch.setattr(fla_config_pin, "installed_triton_version", lambda: "3.9.0")
        with pytest.raises(SystemExit) as err:
            pact_campaign.main(["capture-hessians", str(spec_path), str(deep_parent / "ch-unknown")])
        assert err.value.code == 2 and "no pinned GB10 FLA config set" in capsys.readouterr().err
        monkeypatch.setattr(pact_campaign.shutil, "rmtree", failing_rmtree)

        # On a successful CPU plan, staging cleanup EBUSY surfaces loudly instead of returning 0 silently.
        with pytest.raises(SystemExit) as err:
            pact_campaign.main(["plan", str(spec_path), str(deep_parent / "plan-ebusy")])
        stderr = capsys.readouterr().err
        assert err.value.code == 2 and "Device or resource busy" in stderr and str(leftovers[-1]) in stderr
        monkeypatch.setattr(pact_campaign.shutil, "rmtree", real_rmtree)
        monkeypatch.delenv("FLA_CACHE_MODE", raising=False)
        for p in leftovers:
            real_rmtree(p, ignore_errors=True)

        # Caller-supplied TMPDIR alone is preserved for model staging without PRISMAQUANT_TMPDIR override.
        caller_tmp = tmp_path / "caller-tmp"
        caller_tmp.mkdir()
        writable_home = tmp_path / "caller-home"
        writable_home.mkdir()
        monkeypatch.setenv("TMPDIR", str(caller_tmp))
        monkeypatch.setenv("HOME", str(writable_home))
        monkeypatch.setattr(tempfile, "tempdir", None)
        observed.clear()
        pact_campaign.main(["plan", str(spec_path), str(deep_parent / "stage2-caller")])
        assert observed["temp_parent"] == caller_tmp
        assert observed["env"]["PRISMAQUANT_TMPDIR"] is None
        assert observed["env"]["TMPDIR"] == str(caller_tmp)
        assert observed["env"]["HOME"] == str(writable_home)
        with tempfile.NamedTemporaryFile() as after:
            assert Path(after.name).parent == caller_tmp
    finally:
        readonly_cwd.chmod(0o755)
        no_search_home.chmod(0o755)


def test_campaign_capture_guard_splits_cuda_device_from_cgroup_cap(tmp_path, monkeypatch):
    import math
    from prismaquant import memory_management
    from prismaquant.pact_campaign_probe import campaign_capture_guard
    from prismaquant.pact_campaign_workspace import stage1_space

    cgroup = tmp_path / "cgroup"
    (cgroup / "job").mkdir(parents=True)
    # Match Spark GB10 75% per-job cgroup cap (90.375 GiB) on a 120.5 GiB UMA box.
    gb10_total = 129_386_000_000
    (cgroup / "job" / "memory.max").write_text(str(97_039_495_168))
    (cgroup / "job" / "memory.current").write_text(str(2_740_363_264))
    (cgroup / "job" / "memory.stat").write_text(
        "anon 2342641664\nfile 397721600\nshmem 0\nfile_dirty 0\nfile_writeback 0\n"
    )
    membership = tmp_path / "proc-cgroup"
    membership.write_text("0::/job\n")

    real_guard = memory_management.CaptureMemoryGuard

    class _BoundGuard(real_guard):
        def __init__(self, dev, *a, **kw):
            super().__init__(dev, *a, cgroup_root=cgroup, membership=membership, **kw)

    monkeypatch.setattr(memory_management, "CaptureMemoryGuard", _BoundGuard)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _dev: SimpleNamespace(total_memory=gb10_total, is_integrated=True))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 2_100_000_000)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    allocator_state = {"fractions": {0: 1.0}, "set_calls": []}

    def get_fraction(device=None):
        if isinstance(device, bool) or not isinstance(device, int):
            raise ValueError(f"Expected integer device index, got {device!r}")
        return allocator_state["fractions"][device]

    def set_fraction(fraction, device=None):
        if isinstance(device, bool) or not isinstance(device, int):
            raise ValueError(f"Expected integer device index, got {device!r}")
        allocator_state["fractions"][device] = fraction
        allocator_state["set_calls"].append((device, fraction))

    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", get_fraction)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", set_fraction)

    avail = [118_000_000_000]
    monkeypatch.setattr(memory_management, "_host_memory_info", lambda: (avail[0], gb10_total))

    cpu_guard = campaign_capture_guard("cpu")
    assert not cpu_guard.separate_reservations and cpu_guard.device_bytes is None
    assert allocator_state["set_calls"] == []

    cuda_guard = campaign_capture_guard("cuda")
    expected_device = gb10_total - max(
        memory_management.DEFAULT_HOST_FLOOR_BYTES + real_guard.MARGIN_BYTES,
        gb10_total // 8,
    )
    assert cuda_guard.separate_reservations and cuda_guard.device_bytes == expected_device
    assert allocator_state["set_calls"] == [(0, pytest.approx(expected_device / gb10_total))]
    # Admits Qwen4-35B-A3B layer-0 split reservation (7.0 GB CPU + 80.2 GB GPU) cleanly.
    memory_management.reserve_allocation(
        cuda_guard.check, "resident_source:before_layer:0", cpu_bytes=7_000_000_000, device_bytes=80_200_000_000
    )
    cuda_guard_dev = campaign_capture_guard("cuda")
    with pytest.raises(RuntimeError, match="capture device memory refusal"):
        memory_management.reserve_allocation(
            cuda_guard_dev.check, "too-much-gpu", cpu_bytes=1_000_000, device_bytes=expected_device
        )
    avail[0] = 60_000_000_000
    cuda_guard_low = campaign_capture_guard("cuda")
    with pytest.raises(RuntimeError, match="capture physical memory refusal"):
        memory_management.reserve_allocation(
            cuda_guard_low.check, "too-low-host", cpu_bytes=7_000_000_000, device_bytes=80_200_000_000
        )
    # Preserves a tighter existing allocator fraction without widening it.
    avail[0] = 118_000_000_000
    allocator_state["fractions"][0] = 0.5
    allocator_state["set_calls"].clear()
    tighter_guard = campaign_capture_guard("cuda")
    assert tighter_guard.device_bytes == math.floor(0.5 * gb10_total)
    assert allocator_state["fractions"][0] == 0.5
    assert allocator_state["set_calls"] == []
    # Tightens a looser existing allocator fraction down to expected_device.
    allocator_state["fractions"][0] = 0.95
    looser_guard = campaign_capture_guard("cuda")
    assert looser_guard.device_bytes == expected_device
    assert allocator_state["set_calls"] == [(0, pytest.approx(expected_device / gb10_total))]
    weight = torch.empty((248320, 2048), device="meta", dtype=torch.bfloat16)
    record = dict(blob_bytes=512_000_000, identity=dict(recipe=dict(body="window", window_bits=14, q256=1024)))
    workspace = stage1_space({"lm_head": weight}, {"lm_head": record}, cuda=True, sigma_bytes=1 << 20, graph_bytes=0)
    workspace.check(looser_guard.check)
    assert looser_guard.last["future_allocation_bytes"] >= 1_017_118_720
    (cgroup / "job/memory.max").write_text(str(2_342_641_664 + real_guard.MARGIN_BYTES + (2 << 20)))
    with pytest.raises(RuntimeError, match="capture CPU memory refusal"):
        workspace.check(looser_guard.check)
    # A discrete 8 GiB card keeps an eighth back. The host floor lives in host RAM, not in VRAM.
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _dev: SimpleNamespace(total_memory=8 << 30, is_integrated=False))
    allocator_state["fractions"][0] = 1.0
    assert campaign_capture_guard("cuda").device_bytes == 7 << 30


@pytest.mark.parametrize("layers", [0, 1, 2, 3])
def test_qwen4_v83_wave_admission(tmp_path, monkeypatch, layers):
    from prismaquant import memory_management as memory
    from prismaquant.pact_campaign_probe import _stage1_layer_bytes, _SwiGLU
    from prismaquant.pact_campaign_workspace import stage1_space, stage1_waves, reserve_stage1_wave

    gib = 1 << 30
    reserved, device_limit = round(65.68 * gib), round(102.50 * gib)
    budget = device_limit - reserved
    (tmp_path / "membership").write_text("0::/\n")
    for name, value in {"memory.max": 90 * gib, "memory.current": 3 * gib,
                        "memory.stat": "anon 0\nfile 0\nshmem 0\nfile_dirty 0\nfile_writeback 0"}.items():
        (tmp_path / name).write_text(str(value))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: reserved)
    monkeypatch.setattr(memory, "_host_memory_info", lambda: (memory.DEFAULT_HOST_FLOOR_BYTES + budget, round(120.5*gib)))
    guard = memory.CaptureMemoryGuard("cuda", device_bytes=device_limit, cgroup_root=tmp_path, membership=tmp_path/"membership")
    config = SimpleNamespace(num_hidden_layers=40, hidden_size=2048, vocab_size=248320, head_dim=256,
        hc_count=4, hc_lowrank=256, num_attention_heads=16, num_experts=256, num_experts_per_tok=8,
        moe_intermediate_size=512, shared_expert_intermediate_size=512, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_value_heads=32, layer_types=(["linear_attention"]*3 + ["full_attention"])*10)
    dense_rates = {"BF16": [512,768,1024,1280,1536,2048,2560,3072,3584], "E4M3": [512,768,1024,1088,1280,1536,2048],
                   "E2M1x2": [512,640,768,896,1024]}
    routed_rates = {"BF16": [512,640,768,896,1024,1280,1536,2048], "E4M3": [512,768,1024,1280],
                    "E2M1x2": [384,512,640,768,896,1024]}
    def weight(shape):
        return torch.empty(shape, device="meta", dtype=torch.bfloat16)
    dense, stacks, traces, rosters = {}, {}, {}, []
    if not layers:
        dense["head"] = SimpleNamespace(out_features=248320)
        rosters.append((40, {"head": weight((248320,2048))}, dense_rates))
    for layer in range(layers):
        shapes = [[(32,2048)]*2, [(8192,2048),(4096,2048)], [(2048,4096)], [(2048,512)], [(512,2048)]*2]
        if layer == 1:
            shapes.append([(8192,2048),(2048,2048)])
        for block, group in enumerate(shapes):
            weights = {(layer,block,i): weight(shape) for i,shape in enumerate(group)}
            dense.update({n: SimpleNamespace(out_features=w.shape[0]) for n,w in weights.items()})
            rosters.append((layer, weights, dense_rates))
        shapes = [(512,2048),(512,2048),(2048,512)]
        rosters.append((layer, {(e,i): weight(shape) for e in range(256) for i,shape in enumerate(shapes)}, routed_rates))
        module = SimpleNamespace(gate_up_proj=weight((256,1024,2048)), down_proj=weight((256,2048,512)))
        stacks[layer] = module, ("gate_up_proj","down_proj"), layer
        traces[layer] = {"topk_ids": torch.empty((256,512,8), device="meta")}
    boundary = 512 * 2048 * 4 * 2
    plans = []
    for at in sorted({layer for layer, _, _ in rosters}, reverse=True):
        graph = _stage1_layer_bytes(config, at, 512, 4096 if layers else 2048,
                                    {n: m for n, m in dense.items() if (40 if n == "head" else n[0]) == at},
                                    [stack for stack in stacks.values() if stack[2] == at], traces, 16, boundary,
                                    swiglu={(e, 0): _SwiGLU((e, 1), (e, 2), None) for e in range(256)} if layers else None)
        spaces = {}
        for i, (layer, weights, rates) in enumerate(rosters):
            for grid, rungs in rates.items():
                for rate in rungs if layer == at else ():
                    recipe = dict(grid=grid, q256=rate, body="window", window_bits=14)
                    # Body bytes plus an upper bound for row scales, tables and metadata.
                    records = {n: dict(blob_bytes=w.numel()*rate//2048 + 2*w.shape[0] + (1<<20),
                                       identity=dict(recipe=recipe)) for n,w in weights.items()}
                    spaces[i,grid,rate] = stage1_space(weights, records, cuda=True, sigma_bytes=1<<20, graph_bytes=graph,
                                                       entry_bytes=dict.fromkeys(weights, 4 * 4096**2 + 4096) if layers else None)
        waves = stage1_waves(spaces, guard)
        assert Counter(key for wave in waves for key in wave) == Counter(spaces.keys())
        requests = []
        def check(label, **kwargs):
            reading = guard.check(label, **kwargs)
            requests.append((reading["future_allocation_bytes"], reading["future_device_allocation_bytes"]))
            return reading
        check.separates_cpu_and_device_reservations = True
        peaks = []
        for wave in waves:
            requests.clear()
            assert reserve_stage1_wave(check, wave, spaces)
            peaks.append((max(device for _, device in requests), max(cpu+device for cpu,device in requests)))
        assert all(device <= budget and physical <= budget for device, physical in peaks)
        plans.append((at, len(waves), peaks))
    print(f"Qwen4 v83 layers={layers} (layer, waves, (device, physical) bytes)={plans}")
    # One layer's menu fits one wave on the GB10 budget.
    assert [(at, count) for at, count, _ in plans] == ([(at, 1) for at in reversed(range(layers))] or [(40, 1)])
    if not layers:
        assert 33*gib < plans[0][2][0][0] <= plans[0][2][0][1] < 34*gib
    else:
        assert all(physical < budget - 3*gib for _, _, peaks in plans for _, physical in peaks)


def _score_row_fixture(source, render, hessians=None):
    from prismaquant.pact_campaign_wire import _check_renders

    cell = {}
    _check_renders({"p": source}, {("p", "R256"): render}, hessians, cells={"p": {"R256": cell}}, pqx=True)
    return cell


@pytest.mark.parametrize("bad,reason", [
    ([float("nan"), 1.], "non-finite"), ([float("inf"), 1.], "non-finite"),
    ([0., 0.], "row collapse"), ([1e-12, 0.], "row collapse"),
    ([-1., 0.], "sign-flip"), ([5.5, 0.], "rel_l2 blowup")])
def test_scored_wire_row_health(monkeypatch, bad, reason):
    from prismaquant import pact_campaign_wire as wire

    source = torch.eye(2).flip(0)
    rendered = source.clone()
    rendered[1] = torch.tensor(bad)
    monkeypatch.setattr(wire, "HEALTH_TILE_ELEMENTS", 2)
    cell = _score_row_fixture(source, rendered)
    assert re.search(rf"p/R256 unweighted .*row=1 {reason}.*cos=.*rel_l2=.*unhealthy=1/2", cell["wire_health"])


def test_row_energy_separates_v88_damage_from_v89_low_rate_loss():
    # L37/E102 ch131 has positive cosine and relative H error below one.
    source = torch.ones(512, 2)
    source[131] = torch.tensor([100., 0.])
    render = source.clone()
    render[0] *= -.005
    h = torch.eye(2)
    assert "wire_health" not in _score_row_fixture(source, render, {"p": h})
    render[131] = torch.tensor([21., 41.])
    cell = _score_row_fixture(source, render, {"p": h})
    assert re.search(r"H-weighted .*row=131 row energy.*cos=0\.4.*rel_l2=0\.8", cell["wire_health"])
    h[0, 0] = torch.nan
    with pytest.raises(ValueError, match="non-finite Stage 0 Hessian"):
        _score_row_fixture(source, render, {"p": h})


def test_pqx_unweighted_energy_and_sign_checks():
    from prismaquant.pact_campaign_wire import _wire_health

    # A unit source row permits squared error 20, including equality.
    assert _wire_health("p", "low", torch.tensor([[1., 0.]]), torch.tensor([[3., 4.]]), pqx=True) is None
    source = torch.ones(512, 1)
    source[0], source[1] = .2, 5.
    render = source.clone()
    render[0], render[1] = .67, .7  # A small row with high relative error and a large row with error near 18 means.
    assert _wire_health("p", "low", source, render, pqx=True) is None
    render[1] = .1
    assert "row=1 row energy" in _wire_health("p", "low", source, render, pqx=True)
    render[1], render[2] = 5., -1.
    assert "row=2 sign-flip" in _wire_health("p", "low", source, render, pqx=True)


def test_scored_wire_psd_null_rows_and_low_rate_noise():
    source = torch.tensor([[1., 50.], [0., 1.], [0., 0.], [0., 1e-10]])
    rendered = source.clone()
    h = torch.diag(torch.tensor([1., 0.]))

    def check(metric=h):
        return _score_row_fixture(source, rendered, lambda _: metric)

    # The mean row energy is 625.5. The PQX limit is 12,510.
    rendered[1, 1] = 112.  # Squared error 12,321 in the null space.
    assert "wire_health" not in check()
    rendered.copy_(source)
    rendered[3, 1] = -1e-10
    assert "wire_health" not in check()
    rendered[1, 0] = .1
    assert "wire_health" not in check()
    for row, col, value, mode, reason in (
            (0, 0, -1., "H-weighted", "sign-flip"), (0, 0, 4., "H-weighted", "rel_l2"),
            (1, 0, 4., "H-weighted", "row energy"), (1, 1, -25., "unweighted", "sign-flip"),
            (1, 1, 113., "unweighted", "rel_l2"),  # Squared error 12,544.
            (2, 0, .5, "unweighted", "dead-row leak"), (2, 1, .5, "unweighted", "dead-row leak")):
        rendered.copy_(source)
        rendered[row, col] = value
        if row == 0:
            assert "wire_health" not in check(None)
        assert re.search(rf"{mode} .*row={row} {reason}", check()["wire_health"])
    source = torch.randn(32, 256, generator=torch.Generator().manual_seed(6363))
    for rendered in (source.sign() * .8, source.round().clamp(-1, 1)):
        assert "wire_health" not in check(None)
        assert "wire_health" not in check(torch.eye(256))


def test_live_row_with_negative_fp32_energy():
    # FP32 rounds the off-diagonal product up and both diagonal products down.
    v = 1 + torch.tensor([3., 2.]) / 8192
    h = torch.outer(v, v)
    w = torch.tensor([[1., -1.], [1., 1.], [0., 0.]])
    r = w.clone()
    r[0, 0] += .01
    assert (w * (w @ h)).sum(1)[0] < 0 < (r * (r @ h)).sum(1)[0]
    assert "wire_health" not in _score_row_fixture(w, r, {"p": h})
    r[0, 0] += 100
    msg = _score_row_fixture(w, r, {"p": h})["wire_health"]
    assert "H-weighted" in msg and "cos=undefined, rel_l2=undefined" in msg


def test_stage1_checks_all_routed_formats_once_per_gram_and_skips_head(tmp_path, put):
    from prismaquant.pact_campaign_probe import _stage1_hessians
    from prismaquant.pact_campaign_wire import _check_renders

    torch.save(dict(hessian=torch.diag(torch.tensor([1., 0.])), count=1), tmp_path / "gram")
    pin = file_pin(tmp_path / "gram", base=tmp_path)
    entries = dict(gate=pin, up=pin, lm_head=pin)
    ref = put("ref", dict(canonical_capture=put("capture", dict(entries=entries))))
    plan = dict(expert_units={f"{role}.0": dict(tensor=f"{role}.weight") for role in ("gate", "up")},
                source_keys={"lm_head": "lm_head.weight"})
    weights = dict.fromkeys(["gate.0", "up.0", "lm_head"], torch.tensor([[1., 10.]]))
    load, sizes, keys = _stage1_hessians(plan, dict(hessian_reference=ref), tmp_path, "all", weights)
    assert sizes.keys() == {"gate.0", "up.0"} and load("lm_head") is None
    renders = {(n, fmt): w.clone() for n, w in weights.items() for fmt in ("low", "high")}
    renders["lm_head", "low"][0, 0] = -4
    renders["up.0", "high"][0, 0] = -4
    calls = Mock(wraps=load)
    with pytest.raises(ValueError, match=r"up.0/high H-weighted .*sign-flip"):
        _check_renders(weights, renders, calls, gram_keys=keys, pqx=True)
    assert sum(call.args[0] in sizes for call in calls.call_args_list) == 1
    renders["up.0", "alias"] = renders["up.0", "high"]
    cells = {n: {f: {} for u, f in renders if u == n} for n in weights}
    _check_renders(weights, renders, load, gram_keys=keys, pqx=True, cells=cells)
    assert "sign-flip" in cells["up.0"]["high"]["wire_health"]
    assert cells["up.0"]["alias"] == cells["up.0"]["high"]
    assert "wire_health" not in cells["up.0"]["low"]
    assert "wire_health" not in cells["lm_head"]["low"]


def test_stage1_packs_the_minimum_number_of_waves():
    from prismaquant.pact_campaign_workspace import Stage1Space, stage1_waves

    def fits(label, *, reserve_bytes):
        return reserve_bytes <= 11
    guard = SimpleNamespace(reservation_probe=lambda: fits, check=fits)
    spaces = dict(enumerate(Stage1Space(size, score=1) for size in (6, 5, 3, 2, 2, 2)))
    waves = stage1_waves(spaces, guard)
    assert sorted(sorted(spaces[key].renders for key in wave) for wave in waves) == [[2, 2, 6], [2, 3, 5]]

    # The small decode needs all the scratch. The large render fits after it.
    spaces = {"large": Stage1Space(7, score=1), "small": Stage1Space(2, decode=9, score=1)}
    assert stage1_waves(spaces, guard) == [["small", "large"]]
    # A source read holds 1 device byte and 2 host bytes during scoring. 4 + 4 + 1 + 1 + 2 exceeds 11.
    spaces = {k: Stage1Space(4, score=1).beside(1, 2) for k in range(2)}
    assert stage1_waves(spaces, guard) == [[0], [1]]


@pytest.mark.parametrize("width, wires", [(2, mode) for mode in ("local", "symlink", "absolute")]
                         + [(width, "local") for width in ("omitted", None, 0, -1, True, "2")])
def test_stage1_layer_jobs(tmp_path, tmp_path_factory, campaign_checkout, put, width, wires):
    model, outside = tmp_path / "model", tmp_path / "external"
    external, work = outside / "producer", (outside if wires == "symlink" else tmp_path) / "work"
    model.mkdir()
    work.mkdir(parents=True)
    dense, moe, fixed, head = "model.layers.0.dense", "model.layers.2.experts", "model.layers.1.fixed", "lm_head"
    expert_units = {f"{moe}.{i}.{role}": dict(expert=i) for i in range(2) for role in ("gate", "up")}
    blocks = [dict(module=dense, layer_index=0, members=[dense]), dict(module=moe, layer_index=2, members=list(expert_units))]
    topo = put("topo", dict(blocks=blocks, fixed_wire_manifest=dict.fromkeys((fixed, head), BF + "_R1024")))
    plan = put("plan", dict(model=str(model), topology_sha256=topo["sha256"], tensor_parallel=1, shared_files={},
                            stacks={moe: {}}, expert_units=expert_units, source_keys={head: "lm_head.weight"},
                            fixed_members={name: [name] for name in (fixed, head)}))
    bounds = [(dense, 0, 1), (moe, 0, 2), (moe, 2, 4), (head, 0, 1), (fixed, 0, 1)]
    parts = []
    for block, start, end in bounds:
        entry = work / f"wire-{block}-{start}-{end}"
        root = entry if wires == "local" else external / entry.name / "output"
        identity = dict(block=block, start=start, end=end)
        ref = write(root, "wire-shard.json", codec.encoded(dict(inputs=identity)))
        absolute = ref | dict(path=str(root / ref["path"]))
        write(entry if wires == "absolute" else root, "wire-shard.pin.json",
              codec.encoded(absolute if wires == "absolute" else ref))
        if wires == "symlink":
            entry.symlink_to(root, target_is_directory=True)
        parts.append(identity | dict(wire_shard=absolute))
    out = (tmp_path if wires == "local" else external) / "jobs"
    cache = {"source_digest_cache": str(outside / "cache")} if wires == "absolute" else {}
    spec = dict(stage="stage1", image=QWEN4_IMAGE, plan_inputs=plan, topology=topo, measurement=cache,
                work_dir=str(work), experts_per_shard=1)
    if width != "omitted":
        spec["layers_per_shard"] = width
    # A tier lies outside every read-only input mount, and the planner mounts the pinned inputs' base read only.
    tiers = ([dict(path=str(tmp_path_factory.mktemp("nvme")), bytes_per_second=1.5e9, max_bytes=1 << 30)]
             if width == 2 else None)
    if tiers:
        spec["scratch_tiers"] = tiers
    if width not in ("omitted", 2):
        with pytest.raises(ValueError, match="invalid layers_per_shard"):
            jobs(spec, tmp_path, out, out)
        assert not out.exists()
        return
    jobs(spec, tmp_path, out, out)
    rows = campaign_json((out / "jobs.json").read_bytes())
    payloads = [read_pin(out, row["spec"]) for row in rows]
    for row in rows:
        launch = campaign_json(row["argv"][4].encode())
        assert launch["env"]["PYTHONPATH"] == "/workspace"
        assert launch["env"]["FLA_CACHE_MODE"] == "strict"
        assert launch["checkout_mount"]["readonly"] and launch["checkout_mount"]["target"] == "/workspace"
        if tiers:
            # The tiers seal into the launch only: a writable identity mount each and the declared env.
            assert campaign_json(launch["env"]["PRISMAQUANT_SCRATCH_TIERS"].encode()) == tiers
            assert dict(source=tiers[0]["path"], target=tiers[0]["path"], readonly=False) in launch["container"]["mounts"]
            import json
            from prismaquant.campaign_container_spec import validate_pact_mounts
            link = tmp_path / "pinned-tier"
            link.is_symlink() or link.symlink_to(campaign_checkout[0], target_is_directory=True)
            # Refused: no ceiling, the pool, a symlink into the checkout, the checkout, a read-only input.
            for bad in ([dict(tiers[0], max_bytes=0)], [dict(tiers[0], path="/mnt/shared/spill")],
                        [dict(tiers[0], path=str(link))], [dict(tiers[0], path=str(campaign_checkout[0] / "tier"))],
                        [dict(tiers[0], path=str(work / "tier"))]):
                forged = launch | dict(env=launch["env"] | dict(PRISMAQUANT_SCRATCH_TIERS=json.dumps(
                    bad, sort_keys=True, separators=(",", ":"))), container=launch["container"] | dict(
                        mounts=[*launch["container"]["mounts"],
                                dict(source=bad[0]["path"], target=bad[0]["path"], readonly=False)]))
                with pytest.raises(RuntimeError, match="scratch tier needs a writable identity mount"):
                    validate_pact_mounts(forged, "stage1", forged["container"]["mounts"], campaign_checkout[0])
    if width == "omitted":
        assert [row["name"] for row in rows] == [f"b2-{b}-{s}-{e}" for b, s, e in bounds]
        assert [{k: payload[k] for k in part} for payload, part in zip(payloads, parts, strict=True)] == parts
        return
    assert [p["shards"] for p in payloads] == [[parts[0], parts[4]], parts[1:4]]
    assert [row["name"] for row in rows] == ["b2-chunk-0-l0-1", "b2-chunk-1-l2-3"]
    expected = {work: True, work / "b2-bundles": False} | ({external: True} if wires != "local" else {})
    expected.update((Path(path), False) for path in cache.values())
    for row, payload in zip(rows, payloads, strict=True):
        assert not parts[0].keys() & payload.keys()
        mounts = campaign_json(row["argv"][4].encode())["container"]["mounts"]
        assert row["argv"][-1] == str(work / "b2-bundles" / row["name"])
        assert {Path(m["target"]): (m["source"], m["readonly"]) for m in mounts
                if Path(m["target"]).is_relative_to(work) or Path(m["target"]).is_relative_to(outside)} == {
                    path: (str(path), ro) for path, ro in expected.items()}


def test_pinned_planning_assigns_the_host_to_each_job(campaign_checkout, put, tmp_path):
    from dataclasses import asdict
    from prismaquant.pact_shard_planner import HostEnvelope, LayerCostProfile

    numeric = dict(device_arch="sm_121", dtype_contract="bf16", grouped_backend="eager",
                   image_digest="sha256:" + "a" * 64)
    hosts = [HostEnvelope(name, 128_000_000_000) for name in ("sparklina", "sparky")]
    work, out = tmp_path / "work", tmp_path / "jobs"
    (tmp_path / "model").mkdir()
    blocks = [dict(module=f"layers.{i}.dense", members=[f"proj{i}"], layer_index=i) for i in (0, 4)]
    topology = put("topo", dict(blocks=blocks))
    plan = put("plan", dict(topology_sha256=topology["sha256"], model=str(tmp_path / "model"), shared_files={},
                            fixed_members={}, stacks={}))
    for block in blocks:
        root = work / f"wire-{block['module']}-0-1"
        ref = write(root, "wire-shard.json", codec.encoded(dict(inputs=dict(block=block["module"], start=0, end=1))))
        write(root, "wire-shard.pin.json", codec.encoded(ref))
    profile = dict(plan_inputs_sha256=plan["sha256"], layers=[asdict(LayerCostProfile(1, 2, 3))] * 5, boundary_slot_bytes=1,
                   hosts=list(map(asdict, hosts)))
    scope = dict(capture=numeric, serving=numeric | dict(image_digest="b" * 64))
    spec = dict(stage="stage1", image="capture@" + numeric["image_digest"], plan_inputs=plan, topology=topology,
                numeric_scope=scope, measurement={}, work_dir=str(work), experts_per_shard=1, stage1_planning=put("profile", profile))
    jobs(spec, tmp_path, out, out)
    rows = campaign_json((out / "jobs.json").read_bytes())
    assert [(row["name"], row["placement"], row["allowed_hosts"]) for row in rows] == [
        ("b2-chunk-0-l0-0", "host:sparklina", ["sparklina"]), ("b2-chunk-1-l4-4", "host:sparky", ["sparky"])]
    assert [read_pin(out, row["spec"])["shards"][0]["block"] for row in rows] == [b["module"] for b in blocks]
    assert all(read_pin(out, row["spec"])["expected_numeric_class"] == numeric for row in rows)
    with pytest.raises(ValueError, match="plan"):
        jobs(spec | dict(stage1_planning=put("wrong", dict(profile, plan_inputs_sha256="0" * 64))), tmp_path, out, out)
    with pytest.raises(ValueError, match="host"):
        jobs(spec | dict(stage1_planning=put("foreign", dict(profile, hosts=[dict(name="other", device_bytes=1)]))),
             tmp_path, out, out)


def test_signed_latency_decomposition_conserves_each_tick():
    from fractions import Fraction
    from prismaquant.pact_campaign_report import _point_latency_decomposition

    frontier = dict(workload=dict(unit="request", denominator=3, phases=[[4, 0], [512, 2], [1, 1]]), ticks_per_ms=7)
    point = dict(workload_ticks=12, breakdown=dict(
        blocks=[dict(isolated_ticks=[8, 5], site_ticks=[{"x": 1, "y": 3}, {"x": -2}])],
        edges=[dict(phase=1, ticks=7), dict(phase=0, ticks=-2)], checkpoint_ticks=[4, -2]))
    parts = _point_latency_decomposition(point, frontier)
    assert [parts[k + "_workload_ticks"] for k in ("isolated", "site", "boundary", "checkpoint", "commingling")] == [
        7, 2, 1, 2, 5]
    assert parts["commingling_latency_ms"] == Fraction(5, 7)
    with pytest.raises(ValueError, match="workload ticks"):
        _point_latency_decomposition(point | {"workload_ticks": 13}, frontier)


def solve_schedule(fast="0.1", slow="0.2"):
    from prismaquant.pact_campaign_mixed import pqx_block_options
    from prismaquant.pact_v2_binder import PQX_BYTE_SCOPE

    units = {"x": dict(structure="dense", in_features=128, out_features=128)}
    costs = {"x": {"EXL3_K3": dict(b2=1, phase_ms={"1": fast}), "EXL3_K4": dict(b2=0, phase_ms={"1": slow})}}
    blocks = list(pqx_block_options(units, costs, gated=True, degree=1, phase_ms={}))
    fixed = dict(fixed_wire=0, fixed_resident=[0])
    return dict(lane="pqx", byte_scope=PQX_BYTE_SCOPE, blocks=blocks, units=units, fixed=fixed, **fixed)


def test_balanced_decimal_cap_at_thirteen_ticks(tmp_path, put, monkeypatch):
    from prismaquant import pact_campaign, pact_v2_cli

    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    pins = dict(schedule=put("schedule.json", solve_schedule(10, 13)))
    workload = dict(unit="step", phases=[[1, 1]], denominator=1)
    case = dict(objective="decode_ms", workload=workload, caps=dict(wire=16384, latency_ms=20, placement=None, resident=None),
                balanced_selection=dict(loss_weight=2, max_latency_rel="CAP"))
    spec = pins | dict(limits={}, goal="frontier", cases={"case": case})

    def selected(path):
        frontier = campaign_json(path.read_bytes())
        assert sorted(p["workload_ticks"] for p in frontier["points"]) == [10, 13]
        return next(p for p in frontier["points"] if p["point_id"] == frontier["selected_point_id"])

    argv = ["--pact-goal", "frontier", "--pact-objective", "decode_ms", "--pact-wire-cap-bytes", "16384",
            "--pact-latency-cap-ms", "20", "--pact-balanced-loss-weight", "2", "--pact-max-latency-rel", "0.3"]
    for flag, ref in (("physical-schedule", pins["schedule"]), ("workload", put("workload.json", workload))):
        argv.extend([f"--pact-{flag}", str(tmp_path/ref["path"]), f"--pact-{flag}-sha256", ref["sha256"]])
    assert pact_v2_cli.main([*argv, "--output", str(tmp_path/"cli.json")]) == 0
    expected = selected(tmp_path/"cli.json")
    assert (expected["workload_ticks"], expected["assignment"]) == (13, {"x": "EXL3_K4"})
    for name, token in (("number", b'0.3'), ("string", b'"0.3"'), ("below", b'0.29999999999999999999')):
        path = tmp_path / "solve.json"
        path.write_bytes(codec.encoded(spec).replace(b'"CAP"', token))
        campaign_main(["solve", str(path), str(tmp_path/name)])
        point = selected(tmp_path/name/"case/frontier.json")
        if name == "below":
            assert point["workload_ticks"] == 10
        else:
            assert point == expected
    case["balanced_selection"] = None
    put("null.json", spec)
    campaign_main(["solve", str(tmp_path/"null.json"), str(tmp_path/"null")])
    assert "latency_selection" not in campaign_json((tmp_path/"null/case/frontier.json").read_bytes())
    from prismaquant.pact_campaign_io import campaign_case_inputs

    with pytest.raises(ValueError, match="balanced_selection must be a mapping"):
        campaign_case_inputs(spec, case | {"balanced_selection": 2}, schedule=None)


def test_variant_comparison_requires_tier_mapping(tmp_path):
    from prismaquant.pact_campaign_report import compare_variant_frontiers

    for invalid in ([], "fp8", {1: "fp8"}, {"a": 2}):
        with pytest.raises(ValueError, match="tier_by_variant must be a mapping"):
            compare_variant_frontiers({"a": {}, "b": {}}, tmp_path, tier_by_variant=invalid)


def test_legacy_case_named_balanced_selection(tmp_path, put, monkeypatch):
    from prismaquant import pact_campaign

    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    pins = dict(schedule=put("schedule.json", solve_schedule()))
    case = dict(objective="decode_ms", caps=dict(wire=16384, latency_ms=0.3, placement=None, resident=None),
                workload=dict(unit="step", denominator=1, phases=[[1, 1]]))
    put("solve.json", pins | dict(limits={}, goal="frontier",
                                  cases={"ordinary": case, "balanced_selection": case}))
    output = tmp_path / "solve"
    campaign_main(["solve", str(tmp_path/"solve.json"), str(output)])
    ordinary = (output/"ordinary/frontier.json").read_bytes()
    assert campaign_json(ordinary)["caps"]["latency_ms"] == "5404319552844595/18014398509481984"
    assert ordinary == (output/"balanced_selection/frontier.json").read_bytes()


def _solve_job_set(tmp_path, put, monkeypatch, cases, *, work_dir=None):
    """Write a solve job set (cases in their declared order), run its case jobs in reverse, then the serial
    solve and join-solve of the same pinned spec. Returns the published jobs directory and its rows."""
    import json
    from prismaquant import pact_campaign

    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    pins = dict(schedule=put("schedule.json", solve_schedule()))
    case = dict(objective="decode_ms", caps=dict(wire=16384, latency_ms=0.3, placement=None, resident=None),
                workload=dict(unit="step", denominator=1, phases=[[1, 1]]))
    published = tmp_path / "jobs"
    solve = pins | dict(limits={}, goal="frontier",
                        cases={name: case for name in cases})
    # Hand-written, so the declared case order survives; the codec would sort the keys.
    (tmp_path / "jobspec.json").write_text(json.dumps(
        dict(stage="solve", work_dir=str(work_dir or tmp_path / "work"), measurement=solve)))
    campaign_main(["jobs", str(tmp_path / "jobspec.json"), str(published)])
    rows = campaign_json((published / "jobs.json").read_bytes())
    for row in reversed(rows):  # the case jobs may finish in any order
        campaign_main(row["argv"][3:])
    campaign_main(["solve", str(published / "solve.json"), str(tmp_path / "serial")])
    campaign_main(["join-solve", str(published / "join-solve.json"), str(tmp_path / "joined")])
    return published, rows


def _tree(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _drop_one_point(summary):
    """The summary with one of alpha's points left out, its files still on disk."""
    points = summary["cases"]["alpha"]["points"]
    points.pop(next(iter(points)))
    return summary


def test_case_labels_that_share_a_prefix_do_not_collide(tmp_path, put, monkeypatch):
    """Case specs and case results live apart, even when work_dir is the jobs directory (#5819)."""
    published, rows = _solve_job_set(tmp_path, put, monkeypatch, ("alpha", "alpha.json"), work_dir=tmp_path / "jobs")
    assert [row["name"] for row in rows] == ["solve-alpha", "solve-alpha.json"]
    assert _tree(tmp_path / "joined") == _tree(tmp_path / "serial")


def test_per_case_solve_jobs_join_to_the_serial_summary(tmp_path, put, monkeypatch):
    """One CPU solve job per case, joined in the declared order, writes the serial solve's bytes (#5819).

    The operator declares zeta before alpha, so the case jobs follow that order. The pinned solve.json,
    join-solve.json and every summary are canonical JSON, whose keys are sorted: the serial solve and the
    join both write the cases in that one canonical order.
    """
    from prismaquant import pact_campaign

    published, rows = _solve_job_set(tmp_path, put, monkeypatch, ("zeta", "alpha"))
    assert [(row["name"], row["gpus"]) for row in rows] == [("solve-zeta", 0), ("solve-alpha", 0)]
    assert _tree(tmp_path / "joined") == _tree(tmp_path / "serial")
    assert list(campaign_json((tmp_path / "joined/stage3_frontier_summary.json").read_bytes())["cases"]) == list(
        campaign_json((published / "solve.json").read_bytes())["cases"]) == ["alpha", "zeta"]
    join = campaign_json((published / "join-solve.json").read_bytes())
    roots = join["case_results"]
    empty = put("jobs/empty-solve.json", campaign_json((published / "solve.json").read_bytes()) | {"cases": {}})
    for index, (damaged, message) in enumerate((
        (dict(join, case_results=dict(reversed(roots.items()))), "in the declared order"),
        (dict(join, case_results={"zeta": roots["zeta"]}), "one case result per declared case"),
        (dict(join, case_results=roots | {"extra": roots["alpha"]}), "one case result per declared case"),
        (dict(solve={"path": "empty-solve.json", "sha256": empty["sha256"]}, case_results={}),
         "one case result per declared case"),
        (dict(join, case_results=roots | {"alpha": str(tmp_path / "serial")}), "belongs to another solve"),
        (dict(join, case_results=roots | {"alpha": "relative/dir"}), "normalized absolute directory"),
        (dict(join, extra=1), "invalid join-solve spec"),
    )):
        with pytest.raises(ValueError, match=message):
            pact_campaign.join_solve(damaged, published, tmp_path / f"join-{index}")

    alpha = Path(roots["alpha"])
    summary = alpha / "stage3_frontier_summary.json"
    original = summary.read_bytes()
    for index, (raw, message) in enumerate((
        (b"null", "must be a JSON object"), (b"[]", "must be a JSON object"),
        (codec.encoded(campaign_json(original) | {"inputs": None}), "cases are an object"),
        (codec.encoded(campaign_json(original) | {"extra": 1}), "belongs to another solve"),
        (original.replace(b'"alpha/frontier.json"', b'"alpha/./frontier.json"'), "at another path"),
        (codec.encoded(_drop_one_point(campaign_json(original))), "points differ from its frontier"),
    )):
        summary.write_bytes(raw)
        with pytest.raises(ValueError, match=message):
            pact_campaign.join_solve(join, published, tmp_path / f"join-summary-{index}")
    summary.write_bytes(original)

    frontier = alpha / "alpha" / "frontier.json"
    outside = tmp_path / "outside-frontier.json"
    outside.write_bytes(frontier.read_bytes())
    frontier.unlink()
    frontier.symlink_to(outside)  # identical bytes, but outside the case result
    with pytest.raises(OSError):
        pact_campaign.join_solve(join, published, tmp_path / "join-file-link")
    frontier.unlink()
    frontier.write_bytes(outside.read_bytes() + b" ")
    with pytest.raises(ValueError, match="differs from its pin"):
        pact_campaign.join_solve(join, published, tmp_path / "join-tampered")
    frontier.write_bytes(outside.read_bytes())
    moved = alpha.parent / "alpha-moved"
    (alpha / "alpha").rename(moved)
    (alpha / "alpha").symlink_to(moved, target_is_directory=True)
    with pytest.raises(OSError):
        pact_campaign.join_solve(join, published, tmp_path / "join-dir-link")


@pytest.mark.parametrize("stage,section", [("solve", None), ("jobs", "measurement"), ("replay", "solve"), ("solved", "inputs")])
def test_campaign_decimal_policy_slot(stage, section):
    from prismaquant.pact_campaign_io import campaign_solve_json

    cases = {"balanced_selection": {"caps": {"latency_ms": 0.3}, "balanced_selection": {"max_latency_rel": "TOKEN"}}}
    doc = {"cases": cases} if section is None else {section: {"cases": cases}}
    doc.update(stage="solve", metadata={"balanced_selection": {"max_latency_rel": 0.3}})
    parsed = campaign_solve_json(codec.encoded(doc).replace(b'"TOKEN"', b'0.30000000000000000001'), stage=stage)
    case = (parsed[section] if section else parsed)["cases"]["balanced_selection"]
    assert case["balanced_selection"] == {"max_latency_rel": "0.30000000000000000001"}
    assert case["caps"]["latency_ms"] == parsed["metadata"]["balanced_selection"]["max_latency_rel"] == 0.3


# One CPU, under 512 MiB. Check export admission with the small pinned source above.
AUTO = dict(window_source="auto_student_t5")
THRESHOLD = "window_source_kurtosis_threshold"
WINDOW = AUTO | {THRESHOLD: -2.5}
MOE = dict(stacks={"moe": {}}, expert_units={"moe.0.w1": dict(tensor="moe.0.w1.weight")})


def test_multiprobe_b2_scoring_stays_within_wave_tile_budget():
    from torch.utils._python_dispatch import TorchDispatchMode
    from prismaquant import pact_campaign_probe as probe
    from prismaquant.pact_campaign_workspace import stage1_space

    probes, tokens, out_dim, in_dim = 16, 256, 2048, 128
    gen = torch.Generator().manual_seed(5919)
    weight = torch.randn(out_dim, in_dim, generator=gen, dtype=torch.bfloat16)
    rendered = torch.randn(out_dim, in_dim, generator=gen, dtype=torch.bfloat16)
    rows = torch.randn(tokens, in_dim, generator=gen, dtype=torch.float32)
    grad = torch.randn(probes, tokens, out_dim, generator=gen, dtype=torch.bfloat16)
    cfg = SimpleNamespace(num_hidden_layers=1, hidden_size=in_dim, vocab_size=out_dim,
                          num_attention_heads=1, head_dim=in_dim, layer_types=())
    dense = {"head": SimpleNamespace(out_features=out_dim)}
    graph = probe._stage1_layer_bytes(cfg, 1, tokens, in_dim, dense, [], {}, probes, 0)
    rec = {"head": dict(blob_bytes=16, identity=dict(recipe=dict(body="window", window_bits=8, q256=512)))}
    space = stage1_space({"head": weight}, rec, cuda=False, sigma_bytes=0, graph_bytes=graph)
    max_temp_bytes = 0

    class PeakAlloc(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal max_temp_bytes
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor):
                max_temp_bytes = max(max_temp_bytes, out.numel() * out.element_size())
            return out

    contracts = {None: (SimpleNamespace(static_activation_contract=None), ["fmt"])}
    with PeakAlloc():
        scored = probe._projection_scores("head", weight, grad, rows, rows, {("head", "fmt"): rendered}, contracts, {})
    assert max_temp_bytes <= 4 * weight.numel()
    assert grad.nbytes + max_temp_bytes < space.renders + space.score
    dw = (rendered.float() - weight.float()).bfloat16().float()
    expected = torch.stack([((grad[p].float().T @ rows) * dw).sum() for p in range(probes)])
    assert torch.allclose(scored["fmt"], expected, rtol=1e-4, atol=1e-4)

    # Tiny weight with large K*T exercises probe chunking too.
    tiny_w = torch.randn(2, 16, generator=gen, dtype=torch.bfloat16)
    tiny_r = torch.randn(2, 16, generator=gen, dtype=torch.bfloat16)
    tiny_x = torch.randn(64, 16, generator=gen, dtype=torch.float32)
    tiny_g = torch.randn(16, 64, 2, generator=gen, dtype=torch.bfloat16)
    tiny_scored = probe._projection_scores("tiny", tiny_w, tiny_g, tiny_x, tiny_x,
                                           {("tiny", "fmt"): tiny_r}, contracts, {})
    tiny_dw = (tiny_r.float() - tiny_w.float()).bfloat16().float()
    tiny_expected = torch.stack([((tiny_g[p].float().T @ tiny_x) * tiny_dw).sum() for p in range(16)])
    assert torch.allclose(tiny_scored["fmt"], tiny_expected, rtol=1e-4, atol=1e-4)


def test_campaign_source_reload_binds_again_without_a_second_receipt(tmp_path, put):
    from prismaquant.pact_campaign_wire import campaign_source

    source, out = tmp_path / "model", tmp_path / "out"
    config = write(source, "config.json", b"{}")
    shard = source / "model.safetensors"
    save_file({"weight": torch.tensor([7, 11])}, shard)
    plan = dict(model=str(source), config_sha256=config["sha256"], index_sha256=None)
    files = {shard.name: file_sha256hex(shard)}
    spec = dict(source_digest_cache=str(tmp_path / "digests"), source_files=put("files.json", files))
    identity = campaign_source(plan, spec, tmp_path, out)
    assert identity["files"] == files and identity["tensors"] == {"weight": shard.name}
    receipt = out / "source_digest_receipt.json"
    original = receipt.read_bytes()
    assert campaign_source(plan, spec, tmp_path, out, receipt=False) == identity
    assert list(out.iterdir()) == [receipt] and receipt.read_bytes() == original

    save_file({"weight": torch.tensor([7, 11, 13])}, shard)
    with pytest.raises(ValueError, match="original body source identity differs"):
        campaign_source(plan, spec, tmp_path, out, receipt=False)


def test_campaign_replay_requires_rust_even_for_historical_frontiers(tmp_path, monkeypatch):
    from dataclasses import asdict
    from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex
    from prismaquant.pact_campaign_io import campaign_case_inputs
    from prismaquant.pact_v2_binder import replay_pareto_v2, solve_and_publish_v2

    from prismaquant.pact_v2_binder import WorkloadCaps, decode_workload
    from tests.pact_v2_fixtures import pin

    inputs = dict(schedule=pin(tmp_path, "schedule", solve_schedule()), workload=decode_workload(),
                  caps=WorkloadCaps(16384, None, None, 1), objective="decode_ms")
    doc = dict(solve_and_publish_v2(**inputs), solver_backend="python", solver_binary_sha256=None,
               replay_backend=None, independent_python_verified=False)
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    digest = bytes_sha256hex(raw)
    checks = replay_pareto_v2(doc, raw, digest, point_id=None, **inputs)
    assert [check.assignment_sha256 for check in checks] == [p["assignment_sha256"] for p in doc["points"]]
    monkeypatch.setenv("PACT_SOLVE_RS", "/nonexistent/pact-solve-rs")
    monkeypatch.setenv("PACT_SOLVE_RS_SHA256", "a" * 64)
    case_inputs = campaign_case_inputs(
        {"goal": "optimum", "limits": {}},
        {
            "workload": asdict(inputs["workload"]),
            "caps": asdict(inputs["caps"]),
            "objective": inputs["objective"],
        },
        schedule=inputs["schedule"],
    )
    assert "backend" not in case_inputs
    with pytest.raises(FileNotFoundError):
        replay_pareto_v2(doc, raw, digest, point_id=None, **inputs)

    # Also verify _replay_campaign_frontier honors a Rust frontier's recorded backend on a host with no engine.
    from prismaquant.pact_campaign_report import _replay_campaign_frontier
    monkeypatch.delenv("PACT_SOLVE_RS", raising=False)
    monkeypatch.delenv("PACT_SOLVE_RS_SHA256", raising=False)
    rust_doc = dict(doc, solver_backend="rust", solver_binary_sha256="b" * 64)
    rust_raw = DIRECT_ASCII_STRICT.encoded(rust_doc)
    rust_ref = write(tmp_path, "rust_frontier.json", rust_raw)
    monkeypatch.setattr("prismaquant.rust_engines._manifest_docs", lambda: ())
    monkeypatch.setattr("prismaquant.rust_engines._engines", {})
    with pytest.raises(ValueError, match="no pact-solve-rs engine"):
        _replay_campaign_frontier(
            tmp_path,
            {"frontier": rust_ref, "points": {p["point_id"]: {} for p in rust_doc["points"]}},
            {"goal": "optimum", "limits": {}, "cases": {"c": {
                "workload": asdict(inputs["workload"]),
                "caps": asdict(inputs["caps"]),
                "objective": inputs["objective"],
            }}},
            "c",
            {"schedule": inputs["schedule"]},
        )


@pytest.mark.parametrize("stage", ["stage2", "stage4"])
def test_serving_stages_refuse_an_undeclared_extension_bank(stage):
    from prismaquant.campaign_container_spec import validate_container

    spec = {"container": {"image": QWEN4_IMAGE}, "pact_stage": stage, "env": {}}
    validate_container(spec)
    with pytest.raises(RuntimeError, match="unknown PACT container fields"):
        validate_container(spec | {"unapproved_built": {"path": "/unreviewed/bank"}})


@pytest.mark.parametrize("verified", [True, False])
def test_solve_case_replays_only_a_document_without_the_python_proof(tmp_path, monkeypatch, verified):
    from prismaquant import pact_campaign

    doc = dict(complete=True, status="complete", independent_python_verified=verified,
               points=[dict(point_id="p1", assignment={"q": BF})])
    replays = []
    monkeypatch.setattr(pact_campaign, "solve_and_publish_v2", lambda **_: doc, raising=False)
    monkeypatch.setattr(pact_campaign, "replay_pareto_v2", lambda *a, **_: replays.append(a[2]), raising=False)
    monkeypatch.setattr(pact_campaign, "replay_proposal_bytes", lambda _, point, digest: digest.encode(), raising=False)
    name, result = pact_campaign.solve_case("case", root=tmp_path, inputs={})
    digest = file_sha256hex(tmp_path / "case" / "frontier.json")
    assert (name, result["frontier"]["sha256"]) == ("case", digest) and replays == ([] if verified else [digest])
    assert (tmp_path / "case" / "p1" / "replay_proposal.json").read_bytes() == digest.encode()
    assert campaign_json((tmp_path / "case" / "p1" / "assignment.json").read_bytes()) == {"q": BF}


def test_published_engine_roots_fail_closed(tmp_path):
    from prismaquant.campaign_container_spec import published_engine_roots

    good = dict(schema="prismaquant.rust_bins_manifests.v1", architectures=dict(
        aarch64=dict(crates={"a": dict(path="/mnt/shared/rust-bins/aarch64/1/a"), "b": dict(path="/mnt/shared/rust-bins/aarch64/2/b")})))
    manifest = tmp_path / "prismaquant" / "rust_bins_manifests.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(good))
    assert published_engine_roots(tmp_path) == {Path("/mnt/shared/rust-bins/aarch64")}
    crates = good["architectures"]["aarch64"]["crates"]
    refused = [json.dumps(good | dict(schema="other")), json.dumps(good | dict(architectures={})),
               json.dumps(good)[:-1] + ', "schema": "prismaquant.rust_bins_manifests.v1"}',
               json.dumps(good | dict(architectures=dict(aarch64=dict(crates={})))),
               json.dumps(good | dict(architectures=dict(aarch64=dict(crates=crates | {"c": dict(path="/mnt/shared/other/c")}))))]
    for path in ("//mnt/shared/rust-bins/aarch64/1/a", "mnt/a", "/mnt/shared/rust-bins/../a", " /mnt/a", "/mnt/a\x00", "/"):
        refused.append(json.dumps(good | dict(architectures=dict(aarch64=dict(crates={"a": dict(path=path)})))))
    for raw in refused:
        manifest.write_text(raw)
        with pytest.raises(RuntimeError):
            published_engine_roots(tmp_path)
    manifest.unlink()
    (tmp_path / "real.json").write_text(json.dumps(good))
    manifest.symlink_to(tmp_path / "real.json")
    with pytest.raises(ValueError, match="non-symlink"):
        published_engine_roots(tmp_path)


def test_b2_splits_only_rank_local_scales_on_a_shared_input():
    from prismaquant.pact_campaign_probe import measure_b2

    t1 = FP8 + "_R1024"
    t2 = t1 + "@e4m3_per_row_unfloored_t2"
    x = torch.zeros(1, 2048)
    x[0, 0], x[0, 1], x[0, 1024] = 448., 431., 2**-12
    w = torch.zeros_like(x)
    w[0, 1024] = 1
    widths = {"full": 2048, "split": 1024}
    renders = {(n, f): w for n in widths for f in (t1, t2)}
    window = [((n,), x, (w,), torch.ones(1, 1, 1)) for n in widths]
    scores, _ = measure_b2(torch.zeros(1, 1), widths, renders, [t1, t2], {}, 1, windows=[window],
                           structures=dict.fromkeys(widths, "dense"), rank_k=widths)
    assert scores["full", t1] == 2**-25 and scores["split", t1] == 0
    assert scores["full", t2] == scores["split", t2] > 0


def test_early_stop_squares_only_complete_signed_joint_scores(monkeypatch):
    from prismaquant.pact_campaign_probe import measure_b2
    from prismaquant import perturbed_x_cache
    # W subtracts half the output. The activation term on the rendered weight restores it.
    monkeypatch.setattr(perturbed_x_cache, "_activation_qdq", lambda x, *a, **kw: x * 2)
    w = torch.tensor([[4., 2.]])
    x = torch.tensor([[1., 2.]])
    g = torch.ones(1, 1, 1)
    fmt = FP8 + "_R512@e4m3_per_row_unfloored_t2"
    window = [(("q",), x, (w,), g)]
    result, seen = measure_b2(torch.tensor([[0], [0]]), {"q": None}, {("q", fmt): w/2}, [fmt], {},
                              1, structures={"q": "dense"}, windows=[window, window], early_stop_bounds={("q", fmt): 0.})
    assert result == {("q", fmt): 0.} and seen == {"q": 2}


def test_new_alias_upgrades_only_equivalent_ordered_legacy_roles():
    from prismaquant.pact_campaign_jobs import _join_wire_record

    bare = FP4 + "_R896"
    alias = bare + "@e2m1_group16_ue4m3_dynamic_t2"
    old = [dict(identity=dict(dense_slice=dict(row_offset=i), input_global_scale=2.), rel_path=str(i),
                blob_bytes=8, rank_blob_bytes=[4, 4], blob_sha256="f"*64, source_wire_sha256="f"*64) for i in range(2)]
    new = [dict(r, identity=dict(dense_slice=r["identity"]["dense_slice"]), rel_path=f"new{i}",
                weight_wire_key=str(i)*64) for i, r in enumerate(old)]
    catalog = {bare: {"q": deepcopy(old)}}
    for field, value in dict(blob_bytes=9, rank_blob_bytes=[3, 5], blob_sha256="a"*64, source_wire_sha256="a"*64,
                             identity=old[0]["identity"]).items():
        with pytest.raises(ValueError, match="conflicting Stage 1 wire"):
            _join_wire_record(catalog, alias, "q", [new[0], new[1] | {field: value}], repair=False)
        assert catalog == {bare: {"q": old}}
    _join_wire_record(catalog, alias, "q", new, repair=False)
    assert catalog[alias]["q"] == new
    assert catalog[bare]["q"] == [dict(r, weight_wire_key=str(i)*64) for i, r in enumerate(old)]


@pytest.mark.parametrize("sparse", [False, True])
def test_wire_producer_dispatch(tmp_path, campaign_checkout, put, sparse):
    images = {"aarch64-cuda": GLM_IMAGE, "x86_64-rocm": "registry/amd@sha256:" + "a" * 64}
    env = {"capture": {"image": GLM_IMAGE}, "serving": {"image": QWEN4_IMAGE}}
    model = tmp_path / "model"
    model.mkdir()
    fmt = BF + "_R1024"
    topology = put("topology", {"blocks": [dict(module=k, members=[k], candidate_formats=[[fmt, fmt]]) for k in ("a", "b")]})
    request = {}
    if sparse:
        request.update(unit_formats={}, wire_formats={u: [fmt] for u in ("a", "b")})
    plan = dict(model=str(model), topology_sha256=topology["sha256"], stacks={}, fixed_members={},
                architectures=[QWEN4_ARCH], shared_files={})

    def dispatch(name, environment, **options):
        target = tmp_path / name
        jobs(dict(stage="wire-shard", image=QWEN4_IMAGE, topology=topology, work_dir=str(tmp_path / "work"),
                  plan_inputs=put(name + "-plan", plan | dict(environment=environment)),
                  experts_per_shard=1, measurement={}, **request, **options), tmp_path, target, target)
        return [(r, read_pin(target, r["spec"]), json.loads(r["argv"][4]))
                for r in json.loads((target / "jobs.json").read_bytes())]

    for row, payload, launch in dispatch("legacy", env):
        assert row["placement"] == "aarch64"
        assert row["image"] == payload["image"] == launch["container"]["image"] == QWEN4_IMAGE
        assert "producer_platform" not in payload
    for index, invalid in enumerate(({}, {"x86_64-rocm": "registry/amd:latest"}, {"sparc-rocm": GLM_IMAGE})):
        with pytest.raises(ValueError, match="producer"):
            dispatch(f"invalid-{index}", env | {"producers": invalid})
    pins = env | {"producers": images}
    rows = dispatch("mixed", pins, wire_speeds={"celestia": 1.0})
    assert len(rows) == 2
    for (row, payload, launch), (platform, image), placement in zip(rows, images.items(), ("aarch64", "host:celestia"), strict=True):
        assert row["placement"] == placement and row["flux_submit_args"] == ["--requires=" + placement]
        assert row["image"] == payload["image"] == launch["container"]["image"] == image
        assert row["gpus"] == 1
        assert payload["producer_platform"] == launch["producer_platform"] == platform
        assert payload["environment"] == pins and payload["environment"]["serving"]["image"] == QWEN4_IMAGE
        if sparse:
            assert payload["unit_formats"] == {payload["block"]: [fmt]}


@pytest.mark.parametrize("tp", [1, 2])
def test_wire_bundle_admission_before_publication(tmp_path, campaign_checkout, put, tp):
    """One CPU, under 1 MiB of metadata. The checkpoint has no tensor payload."""
    model = tmp_path / "model"
    model.mkdir()
    shapes = dict(proj=(8192, 2048), lm_head=(248320, 2048))
    keys = {u: u + ".weight" for u in shapes}
    if tp == 1:
        header = codec.encoded({keys[u]: dict(shape=shape) for u, shape in shapes.items()})
        (model / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    blocks = [dict(module=u, members=[u], candidate_formats=[("f", "f")], layer_index=i)
              for i, u in enumerate(shapes)]
    topology = put("topology", dict(blocks=blocks))
    amd = {"x86_64-rocm": "registry/amd@sha256:" + "a" * 64}
    env = dict(capture=dict(image=GLM_IMAGE), serving=dict(image=QWEN4_IMAGE), producers=amd)
    plan = dict(model=str(model), topology_sha256=topology["sha256"], stacks={}, fixed_members={},
                architectures=[QWEN4_ARCH], shared_files={}, source_keys=keys, environment=env, tensor_parallel=tp,
                tp_axes=dict(proj="row", lm_head="column"),
                rank_shapes=dict(proj=[8192, 1024], lm_head=[124160, 2048]) if tp == 2 else {})
    spec = dict(stage="wire-shard", topology=topology, work_dir=str(tmp_path / "work"), measurement={},
                plan_inputs=put("plan", plan), layers_per_shard=1, experts_per_shard=1)
    target = tmp_path / "jobs"
    with pytest.raises(ValueError, match="wire-chunk-1-l1-1: estimated wire peak VRAM .*wire producers .*x86_64-rocm"):
        jobs(spec, tmp_path, target, target)
    assert not target.exists()
    env["producers"] = amd | {"aarch64-cuda": GLM_IMAGE}
    rows = list(shard_rows(spec, tmp_path, plan, dict(blocks=blocks)))
    assert [(r["name"], r["platform"]) for r in rows] == [
        ("wire-chunk-0-l0-0", "x86_64-rocm"), ("wire-chunk-1-l1-1", "aarch64-cuda")]


def test_wire_balances_sparse_recipes_and_experts(tmp_path):
    """One CPU, under 1 MiB. Each work unit represents 31040 x 2048 elements."""
    cuda, rocm = "aarch64-cuda", "x86_64-rocm"
    entries = {f: dict(grid="g", q256=q) for f, q in (("a", 512), ("alias", 512), ("b", 640))}
    menu = [(f, f) for f in entries]
    experts = {f"e{i}": dict(expert=i, rows=r, cols=2048) for i, r in enumerate((31040, 93120, 93120))}
    blocks = [dict(module="moe", members=list(experts), candidate_formats=menu)]
    dense = dict(d0=[62080, 2048], d1=[62080, 2048], lm_head=[248320, 2048])
    blocks.extend(dict(module=u, members=[u], candidate_formats=menu) for u in dense)
    plan = dict(environment=dict(producers={rocm: "amd", cuda: "spark"}), stacks={"moe": {}}, fixed_members={},
                expert_units=experts, rank_shapes=dense, format_entries=entries)
    request = dict(e0=["a"], e1=list(entries), e2=["a"], d0=["a", "b"], d1=["b"], lm_head=["a", "alias"])
    spec = dict(stage="wire-shard", measurement={}, experts_per_shard=1, wire_formats=request,
                wire_speeds={"celestia": 1.0})
    rows = list(shard_rows(spec, tmp_path, plan, dict(blocks=blocks)))
    assert [next(iter(row["inputs"]["unit_formats"])) for row in rows] == list(request)
    platforms = [row["platform"] for row in rows]
    assert platforms == [cuda, rocm, cuda, cuda, rocm, cuda]
    costs = [1, 6, 3, 4, 2, 8]
    def makespan(order):
        loads = Counter()
        for platform, cost in zip(order, costs, strict=True):
            loads[platform] += cost
        return max(loads[cuda] / 2, loads[rocm])
    assert makespan(platforms) == 8 < makespan([cuda, rocm] * 3)


def test_wire_row_split_charges_full_hessian(tmp_path):
    """One CPU, under 1 MiB. The per-rank Hessian fits. The full Hessian exceeds 12 GiB."""
    plan = dict(environment=dict(producers={"x86_64-rocm": "amd"}), stacks={}, fixed_members={},
                tensor_parallel=2, rank_shapes=dict(down=[1024, 16384]), tp_axes=dict(down="row"))
    spec = dict(stage="wire-shard", measurement={}, experts_per_shard=1)
    with pytest.raises(ValueError, match="peak VRAM"):
        list(shard_rows(spec, tmp_path, plan, dict(blocks=[dict(module="down", members=["down"])])))


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (2, 2)])
def test_discrete_prices_add_a_host_lookup_and_the_solver_spends_its_vram(tmp_path, tp, ep):
    """A measured raw BF16 lookup also prices BF16_HOST: 0 CUDA bytes, zero B2 and the same wire. Freed VRAM buys a decoder rung."""
    from prismaquant.activation_operators import HOST_BF16_FORMAT as HOST
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_campaign_mixed import lookup_prices
    from prismaquant.pact_embedding import lookup_bytes, world_shards
    from prismaquant.pact_exact_v2 import Limits, solve_pact_v2
    from prismaquant.pact_v2_binder import BlockOption, OperatorUse, WorkloadCaps, _bind_problem, decode_workload
    from tests.pact_v2_fixtures import D, P, census_row, one_block, price

    world, shape = tp * ep, [96, 64]
    shards = lookup_bytes("BF16", shape, tp)
    emb = dict(owner=EMB, runtime_module=EMB_RT, shape=shape, formats=["BF16"], entries={}, reference_format="BF16",
               resident_bytes_by_rank={"BF16": shards})
    costs = {EMB: {"BF16": dict(shape=shape, b2=0, wire_sha256=None)}}
    wire = receipt_fixture(tmp_path, ranks=world)
    scope, records = wire["scope"], []
    for r in range(world):
        stock = f"rank{r}/stock" if r else "stock"
        scope["operators"][stock] = op_row("stock", EMB_RT, (EMB_RT,), (1024,), rank=r)
        records.append(census_row(r, f"embed-{r}", shards[r % tp], [(stock, EMB_RT, "weight")]))
    decoder = []
    for loss, resident, rung in ((0, 20000, 1024), (5, 2000, 512)):
        for r in range(world):
            key = f"op-{rung}" + (f"/rank{r}" if r else "")
            scope["operators"][key] = op_row(BF, "x", ("x",), (rung,), rank=r)
            records.append(census_row(r, key, resident, [(key, "x", "weight")]))
        decoder.append(BlockOption({"x": f"{BF}_R{rung}"}, loss, rung, {D: 1, P: 1},
                                   tuple(OperatorUse(f"op-{rung}" + (f"/rank{r}" if r else ""), "x", ("x",)) for r in range(world)),
                                   (resident,) * world, (0,) * world, (0,) * world))
    wire["checkpoint_rows"] = [dict(phase=p, active_set=[BF], price=price(0)) for p in scope["phases"]]
    wire["inventory_basis"] = "resident_tensors"
    wire["evidence"]["resident_tensors"] = write(tmp_path, "census.json", codec.encoded(dict(
        scope_sha256=ComminglingScope.parse(scope).digest(), modules={k: op["modules"] for k, op in scope["operators"].items()},
        backings=[{k: v for k, v in row.items() if k != "evidence"} for row in records])))
    wire["resident_inventory"] = [dict(row, evidence="resident_tensors") for row in records]
    receipt = ComminglingReceipt.parse(wire, directory=tmp_path, expected_scope=scope)
    legacy, _, legacy_menu, _ = lookup_prices(emb, receipt, costs, {})
    assert set(legacy) == {"owner", "shape", "runtime_module", "reference_format", "blob_bytes"} | ({"tensor_parallel"} if ep > 1 else set())
    # Unified memory, declared or read from a concrete tier, keeps the earlier lookup and menu.
    assert [o.assignment[EMB] for o in legacy_menu] == ["BF16"] and lookup_prices(emb, receipt, costs, {}, True)[::2] == (legacy, legacy_menu)
    lookup, _, menu, frames = lookup_prices(emb, receipt, costs, {}, False)
    host = list(world_shards([8192, 4096] if tp == 2 else [96 * 64 * 2], world))  # one TP-sharded copy in each EP group
    raw, pinned = menu
    assert (raw, pinned.assignment) == (legacy_menu[0], {EMB: HOST}) and lookup["host_resident_bytes_by_rank"] == host
    assert (tuple(pinned.resident_bytes), pinned.loss, pinned.wire_bytes) == ((0,) * world, 0, 96 * 64 * 2)
    assert frames[f"{HOST}/{EMB}"]["lookup_host_resident"] == host and sum(host[:tp]) == 96 * 64 * 2

    def best(lookup, menu, cap):
        schedule = dict(blocks=(tuple(decoder), tuple(menu)), embedding=lookup, fixed_resident=(0,) * world)
        physical = one_block(tmp_path, wire, decoder[0], **schedule).schedule
        caps = WorkloadCaps(None, (cap,) * world, None, None)
        problem = _bind_problem(receipt, physical, decode_workload(), caps, objective="decode_ms").problem
        solved = solve_pact_v2(problem, goal="optimum", limits=Limits())
        assert solved.status == "complete", solved.first_refusal
        point, = solved.points
        assert max(point.totals.resident_by_rank) <= cap
        return point.totals.loss, dict(point.assignment)

    cap = 20000 + max(shards) - 1  # With the raw lookup in VRAM only the low decoder rung fits.
    legacy_loss, legacy_assignment = best(legacy, legacy_menu, cap)
    assert legacy_assignment == {"x": f"{BF}_R512", EMB: "BF16"} and legacy_loss > 0
    assert best(lookup, menu, cap) == (0, {"x": f"{BF}_R1024", EMB: HOST})


@pytest.mark.parametrize("storage", ["I8", "U8"])
def test_logical_parameter_inventory_reconciles_tables_and_packed_experts(storage):
    from prismaquant.pact_campaign_plan import checkpoint_parameter_counts

    expert = "layers.0.ffn.experts.7.w1"
    table = {"table.weight": dict(dtype="F8_E4M3", shape=[12, 64]),
             "table.scale": dict(dtype="F8_E8M0", shape=[12, 2])}
    header = table | {expert + ".weight": dict(dtype=storage, shape=[3, 32]),
                      expert + ".scale": dict(dtype="F8_E8M0", shape=[3, 2]),
                      "norm.weight": dict(dtype="BF16", shape=[64]),
                      "hc_scale": dict(dtype="F32", shape=[3]), "other.scale": dict(dtype="F32", shape=[3])}
    counts = checkpoint_parameter_counts(header, registered_params=set(header), file_backed=table)
    assert counts == {"table.weight": 768, expert + ".weight": 192, "norm.weight": 64, "hc_scale": 3}
    ple = sum(checkpoint_parameter_counts({"table.weight": table["table.weight"]}).values())
    assert ple == 768 and sum(counts.values()) - ple == 259
    header[expert + ".scale"]["shape"] = [2, 3]
    with pytest.raises(ValueError, match="declared MXFP4"):
        checkpoint_parameter_counts(header)
    del header[expert + ".scale"]
    with pytest.raises(ValueError, match="missing checkpoint tensor"):
        checkpoint_parameter_counts(header)


def test_passthrough_identity_hashes_tensor_spans_on_the_io_pool(tmp_path):
    """One CPU, under 1 MiB. Compare each span digest with the tensor's own bytes."""
    from prismaquant import pact_campaign_offload as offload
    from prismaquant.digests import bytes_sha256hex

    tensors = {f"t{i}": torch.arange(4 * (i + 1), dtype=torch.bfloat16) * (i + 1) for i in range(5)}
    mapping = {key: ("a" if key < "t3" else "b") + ".safetensors" for key in tensors}
    for name in set(mapping.values()):
        save_file({k: v for k, v in tensors.items() if mapping[k] == name}, tmp_path / name)

    def own(key):
        return ["BF16", list(tensors[key].shape), bytes_sha256hex(tensors[key].view(torch.uint8).numpy().tobytes())]

    identity = offload.passthrough_identity(tmp_path, mapping, reversed(list(tensors)))
    assert list(identity) == sorted(tensors) and identity == {key: own(key) for key in tensors}
    tensors["t4"] = -tensors["t4"]
    save_file({k: tensors[k] for k in ("t3", "t4")}, tmp_path / "b.safetensors")
    changed = offload.passthrough_identity(tmp_path, mapping, tensors)
    assert {k for k in tensors if changed[k] != identity[k]} == {"t4"} and changed["t4"] == own("t4")
    with pytest.raises(ValueError, match="missing passthrough"):
        offload.passthrough_identity(tmp_path, mapping, ["absent"])


@pytest.mark.parametrize("kind", ["uniform", "teacher"])
@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_stage4_launcher_splits_the_stage2_world_as_its_plan_does(tmp_path, monkeypatch, put, tp, ep, kind):
    """One CPU, under 1 MiB. A student and a Stage 2-bound resident teacher reach the TP x EP check of their plan."""
    from importlib import metadata
    from prismaquant import pact_campaign_gold as gold, pact_campaign_io
    from tools import pact_runtime_measure as measure

    class Reached(Exception):
        pass

    topology = put("topology", {})
    plan = dict(tensor_parallel=tp, topology_sha256=topology["sha256"], shared_files={}, stacks={})
    if ep > 1:
        plan.update(expert_parallel=ep, stacks={"router": {"experts": 4}}, engine_options=dict(enable_expert_parallel=True))
    for name, value in (("require_spark_host", lambda: None), ("measured_environment", lambda *a, **k: None),
                        ("serving_identity", lambda *a: ({}, {"native_extensions": []}, b"{}"))):
        monkeypatch.setattr(measure, name, value)
    version = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: "test" if name == "vllm" else version(name))
    monkeypatch.setattr("prismaquant.checkpoint_identity.SourceSnapshot", lambda *a: SimpleNamespace(watch=lambda path: None))
    monkeypatch.setattr(pact_campaign_io, "loader_inventory", lambda *a, **k: {})
    ranks = gold.serving_ranks
    monkeypatch.setattr(gold, "serving_ranks", lambda scope, plan: (_ for _ in ()).throw(Reached(ranks(scope, plan))))
    spec = dict(kind=kind, plan_inputs=put("plan", plan), topology=topology, image="local/vllm@sha256:" + "a" * 64,
                checkpoint=str(tmp_path), scope={}, receipt={})
    for world in (tp * ep, 2 * tp * ep):
        monkeypatch.setattr(gold, "stage4_scope", lambda spec, base, world=world: _world_scope(world))
        with pytest.raises(Reached if world == tp * ep else ValueError) as stopped:
            measure.measure_arm("stage4", spec, tmp_path, tmp_path / "out")
        assert stopped.value.args[0] == ((tp, ep) if world == tp * ep else
                                         "Gold plan tensor and expert parallel degrees differ from the Stage 2 world")


def test_streamed_teacher_starts_no_vllm_engine(tmp_path, monkeypatch, put):
    """One CPU, under 1 MiB. The plan or the arm names the mode. Each other Stage 4 arm starts vLLM."""
    from prismaquant import pact_campaign_gold as gold
    from prismaquant.pact_v2_promotion import TEACHER_REFERENCE_MODES
    from tools import pact_runtime_measure as measure

    resident, streamed = TEACHER_REFERENCE_MODES
    assert (resident, streamed) == (gold.TEACHER_REFERENCE_RESIDENT, gold.TEACHER_REFERENCE_STREAMED)
    calls = []
    monkeypatch.setattr(measure, "require_spark_host", lambda: calls.append("host"))
    monkeypatch.setattr(measure, "_measure_arm", lambda stage, spec, base, output: calls.append("vllm"))
    monkeypatch.setattr(gold, "streamed_teacher_arm", lambda spec, base, output: calls.append("streamed"))
    plan, streamed_plan = put("plan", {}), put("streamed-plan", {"teacher_reference_mode": streamed})
    for spec, expected in ((dict(kind="teacher", plan_inputs=plan, teacher_reference_mode=streamed), ["host", "streamed"]),
                           (dict(kind="teacher", plan_inputs=streamed_plan), ["host", "streamed"]),
                           (dict(kind="teacher", plan_inputs=plan), ["vllm"]),
                           (dict(kind="teacher", plan_inputs=plan, teacher_reference_mode=resident), ["vllm"]),
                           (dict(kind="uniform", plan_inputs=streamed_plan), ["vllm"])):
        calls.clear()
        measure.measure_arm("stage4", spec, tmp_path, tmp_path)
        assert calls == expected, spec
    for spec in (dict(kind="teacher", plan_inputs=plan, teacher_reference_mode="other"),
                 dict(kind="teacher", plan_inputs=streamed_plan, teacher_reference_mode=resident)):
        with pytest.raises(ValueError, match="teacher reference mode"):
            measure.measure_arm("stage4", spec, tmp_path, tmp_path)


def test_host_reference_lookup_holds_no_cuda_storage():
    """A Stage 2 census of a host-pinned reference has no CUDA owner for the lookup, and prices 0 B."""
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_campaign_mixed import lookup_prices
    from prismaquant.pact_embedding import stock_lookup_owners

    def receipt(*modules):
        scope = SimpleNamespace(operators={"stock": SimpleNamespace(rank=0, family="stock", modules=["norm", *modules])},
                                phases=["decode"], tensor_parallel=1, checkpoint_sha256="c" * 64)
        rows = tuple(SimpleNamespace(rank=0, byte_count=128 * 64 * 2 if m == EMB_RT else 8,
                                     owners=[SimpleNamespace(operator="stock", module=m)]) for m in ("norm", *modules))
        return ComminglingReceipt("fixture", scope, 1, {}, (), (), (), (), "resident_tensors", rows)
    lookup = dict(owner=EMB, runtime_module=EMB_RT, shape=[96, 64], reference_format="BF16_HOST")
    assert stock_lookup_owners(receipt(), lookup) == []
    with pytest.raises(ValueError, match="complete stock census"):
        stock_lookup_owners(receipt(), dict(lookup, reference_format="BF16"))
    with pytest.raises(ValueError, match="differ from the census"):  # a CUDA copy of a host reference
        stock_lookup_owners(receipt(EMB_RT), lookup)
    emb = dict(owner=EMB, runtime_module=EMB_RT, shape=[96, 64], formats=["BF16_HOST"], entries={},
               reference_format="BF16_HOST", resident_bytes_by_rank={"BF16_HOST": [0]})
    costs = {EMB: {"BF16_HOST": dict(shape=[96, 64], b2=0, wire_sha256=None)}}
    priced, owners, (option,), frames = lookup_prices(emb, receipt(), costs, {}, False)
    assert (owners, option.assignment, list(option.resident_bytes), option.wire_bytes) == ([], {EMB: "BF16_HOST"}, [0], 12288)
    assert priced["unified_memory"] is False and frames[f"BF16_HOST/{EMB}"]["lookup_host_resident"] == [12288]
    with pytest.raises(ValueError, match="declared discrete"):
        lookup_prices(emb, receipt(), costs, {}, None)


def test_plan_preserves_memory_topology_and_rejects_price_contradiction(tmp_path):
    """P1-1 regression: plan_inputs keeps unified_memory so a later price spec cannot contradict a UMA plan."""
    from prismaquant.pact_campaign_plan import campaign_plan_documents
    from prismaquant.pact_platform_tiers import resolve_unified_memory

    model = tmp_path / "model"
    write(model, "config.json", codec.encoded(dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
          num_hidden_layers=1, hidden_size=256, vocab_size=64, tie_word_embeddings=False)))
    save_file({n: torch.zeros(64, 256, dtype=torch.bfloat16) for n in
               ("model.layers.0.self_attn.o_proj.weight", "model.embed_tokens.weight", "lm_head.weight")},
              model / "model.safetensors")
    spec = dict(model=str(model), tensor_parallel=1, candidate_formats={"dense": ["BF16"]},
                unified_memory=True)
    plan, _ = campaign_plan_documents(spec, tmp_path)
    assert plan["unified_memory"] is True
    with pytest.raises(ValueError, match="unified_memory must be one boolean in every campaign document"):
        resolve_unified_memory((dict(unified_memory=False), plan))
    with pytest.raises(ValueError, match="unified_memory=True contradicts platform"):
        resolve_unified_memory((plan,), "sm_90")


def test_winning_uniform_control_serializes_bf16_host_and_rejects_decoder_owner():
    """P1-4 regression: layer_config & select_validated_frontier admit BF16_HOST strictly on embedding owners."""
    from prismaquant.footprint import assignment_serialization_sha256
    from prismaquant.layer_config import canonicalize_assignment
    from prismaquant.select_validated_frontier import _layer_config_from_assignment

    decoder = "model.layers.0.self_attn.q_proj"
    assignment = {decoder: "BF16", EMB: "BF16_HOST"}
    serialized = _layer_config_from_assignment(assignment, {decoder: "dense", EMB: "dense"})
    assert serialized[EMB] == "BF16_HOST"
    roundtrip = canonicalize_assignment(serialized)
    assert roundtrip == assignment
    assert assignment_serialization_sha256(roundtrip) == assignment_serialization_sha256(assignment)
    for bad in ({decoder: "BF16_HOST"}, {decoder: "bf16_host"}):
        with pytest.raises(ValueError, match="not an input embedding"):
            canonicalize_assignment(bad)
    with pytest.raises(ValueError, match="not an input embedding"):
        _layer_config_from_assignment({decoder: "BF16_HOST"}, {decoder: "dense"})


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (4, 2)])
def test_raw_lookup_partitions_host_and_device_bytes_by_rank(tp, ep):
    from prismaquant.pact_embedding import embedding_partition, lookup_bytes, lookup_host_bytes, world_shards

    # The device pads 65 vocabulary rows to 128. The host holds only real rows.
    bounds = {1: [(128, 0, 65)], 2: [(64, 0, 64), (64, 64, 65)],
              4: [(32, 0, 32), (32, 32, 64), (32, 64, 65), (32, 65, 65)]}[tp]
    assert [embedding_partition(65, tp, rank) for rank in range(tp)] == bounds
    device = [width * 128 for width, _, _ in bounds]
    host = [(end - start) * 128 for _, start, end in bounds]
    for fmt, gpu, cpu in (("BF16", device, [0] * tp), ("BF16_HOST", [0] * tp, host)):
        assert lookup_bytes(fmt, (65, 64), tp) == gpu
        assert lookup_host_bytes(fmt, (65, 64), tp) == cpu
        assert world_shards(gpu, tp * ep) == tuple(gpu * ep)
        assert world_shards(cpu, tp * ep) == tuple(cpu * ep)


def test_raw_lookup_refuses_codec_payloads():
    from prismaquant.pact_embedding import embedding_menu, lookup_bytes, selected_format

    with pytest.raises(ValueError, match="unsupported embedding format"):
        embedding_menu({"formats": ["BF16", "encoded"]}, unified_memory=False)
    with pytest.raises(ValueError, match="invalid embedding format"):
        selected_format({"format": "encoded"}, {})
    with pytest.raises(ValueError, match="invalid raw embedding format or payload"):
        lookup_bytes("BF16", (65, 64), 2, carry_blob_bytes_by_rank=[16, 8])


def _rco_forward(spec, base, catalog, valid):
    return lambda p, indices: p[:, 1].sum()


def test_rco_campaign_stage(tmp_path):
    catalog = write(tmp_path, "catalog.json", codec.encoded(
        dict(groups=["a"], candidate_formats=["left", "right"], costs=[[1, 3]])))
    spec = dict(catalog=catalog, target=2, config=dict(steps=1), forward_factory=f"{__name__}:_rco_forward")
    path = tmp_path / "spec.json"
    path.write_bytes(codec.encoded(spec))
    out = tmp_path / "rco"
    campaign_main(["rco", str(path), str(out)])
    assert campaign_json((out / "assignment.json").read_bytes()) == {"a": "left"}
    assert campaign_json((out / "rco_receipt.json").read_bytes())["hard_dp_cost"] == 1


@pytest.mark.parametrize("source", ["files", "flags", "spec", "inline", "over", "hash", "partial", "conflict"])
def test_rco_campaign_pricing(tmp_path, put, source, capsys):
    # Hand-written JSON checks the external format independently of the plan writer.
    lane = [["unit", "x"]]
    menu = [dict(assignment=[["a", name]], loss=7, wire=wire, resident=[4], scratch_peak=[2],
                 activation_peak=[1], needs=[], block_ticks=[6], entry=lane, exit=lane)
            for name, wire in (("left", 1), ("right", 3))]
    plan = put("plan", dict(schema="prismaquant.pact_priced_plan.v1", blocks=[menu], edges=[], ticks_per_ms=8, loss_scale=3,
                            fixed_ids=[], first_use=[], checkpoint_ticks=[[[], [2]]], fixed_wire=2,
                            fixed_resident=[3], phase_weights=[[1, 2]], scope_digest="scope", tuple_extensions=0,
                            placement=dict(fixed=[1], charge_activation=True, non_step_peak=None,
                                           pool_gross=None, scratch_overlap=None, activation_overlap=None)))
    limits = dict(wire=3, resident=[7], placement=[11], latency=4, ticks_per_ms=8)
    caps = put("caps", limits)
    catalog = put("catalog", dict(groups=["a"], candidate_formats=["left", "right"], costs=[[1, 3]],
                                  scope_digest="scope"))
    spec = dict(catalog=catalog, target=2, config=dict(steps=1, gumbel_noise=False),
                forward_factory=f"{__name__}:_rco_forward")
    pins = dict(catalog=catalog)
    flags = []
    if source in ("spec", "inline", "conflict"):
        spec["plan"] = pins["plan"] = plan
        spec["caps"] = caps if source == "spec" else limits
        if source == "spec":
            pins["caps"] = caps
    else:
        flags = ["--plan", "plan", "--plan-sha256", plan["sha256"]]
        pins["plan"] = dict(path="plan", sha256=plan["sha256"])
    if source in ("files", "hash", "partial", "conflict"):
        flags += ["--caps", "caps", "--caps-sha256", "0"*64 if source == "hash" else caps["sha256"]]
        pins["caps"] = dict(path="caps", sha256=caps["sha256"])
        if source == "partial":
            flags = flags[:-2]
    elif source in ("flags", "over"):
        flags += ["--wire-cap-bytes", "3", "--resident-cap-bytes", "7", "--placement-cap-bytes",
                  "10" if source == "over" else "11", "--latency-cap-ticks", "4", "--ticks-per-ms", "8"]
    put("spec", spec)
    out = tmp_path / "result"
    argv = ["rco", str(tmp_path / "spec"), str(out), *flags]
    errors = dict(over="exceeds PACT caps", hash="SHA-256 mismatch", partial="must occur together",
                  conflict="duplicate caps")
    if source in errors:
        with pytest.raises(SystemExit) as error:
            campaign_main(argv)
        assert error.value.code == 2 and errors[source] in capsys.readouterr().err
        assert not out.exists()
        return
    campaign_main(argv)
    receipt = campaign_json((out / "rco_receipt.json").read_bytes())
    assert receipt["repricing_verified"] is True
    assert receipt["plan_scope_digest"] == receipt["catalog_scope_digest"] == "scope"
    assert (receipt["plan_ticks_per_ms"], receipt["plan_loss_scale"], receipt["plan_sha256"]) == (8, 3, plan["sha256"])
    assert receipt["pins"] == pins and receipt["plan_caps"] == limits
    assert receipt["repriced_totals"] == dict(wire=3, loss=7, resident_by_rank=[7],
                                               placement_by_rank=[11], workload_ticks=4)


@pytest.mark.parametrize("flag", ["--plan", "--plan-sha256", "--caps", "--caps-sha256", "--wire-cap-bytes",
                                  "--resident-cap-bytes", "--placement-cap-bytes", "--latency-cap-ticks", "--ticks-per-ms"])
def test_rco_flags_are_stage_specific(tmp_path, capsys, flag):
    with pytest.raises(SystemExit) as error:
        campaign_main(["solve", str(tmp_path / "spec"), str(tmp_path / "out"), flag, "1"])
    assert error.value.code == 2 and flag in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--pl", "--wire-cap"])
def test_rco_refuses_abbreviations(tmp_path, capsys, flag):
    with pytest.raises(SystemExit) as error:
        campaign_main(["rco", str(tmp_path / "spec"), str(tmp_path / "out"), flag, "1"])
    assert error.value.code == 2 and f"unrecognized arguments: {flag}" in capsys.readouterr().err


@pytest.mark.parametrize("state", ["empty", "full", "dangling"])
def test_rco_refuses_existing_output_before_factory(tmp_path, put, monkeypatch, capsys, state):
    factory = Mock(side_effect=_rco_forward)
    monkeypatch.setattr(sys.modules[__name__], "_rco_forward", factory)
    catalog = put("catalog", dict(groups=["a"], candidate_formats=["left", "right"], costs=[[1, 3]]))
    put("spec", dict(catalog=catalog, target=2, config=dict(steps=1), forward_factory=f"{__name__}:_rco_forward"))
    out = tmp_path / "out"
    if state == "dangling":
        out.symlink_to(tmp_path / "missing")
    else:
        out.mkdir()
        if state == "full":
            (out / "keep").write_text("keep")
    with pytest.raises(SystemExit) as error:
        campaign_main(["rco", str(tmp_path / "spec"), str(out)])
    assert error.value.code == 2 and f"output exists at {out}" in capsys.readouterr().err
    factory.assert_not_called()


def test_rco_caps_must_use_the_plan_tick_scale(tmp_path, put, monkeypatch, capsys):
    from dataclasses import asdict
    from prismaquant.pact_v2_binder import _bind_case, WorkloadCaps
    from tests.pact_v2_fixtures import historical_frontier_inputs, pin

    inputs = historical_frontier_inputs(tmp_path)
    schedule = json.loads(inputs["schedule"].path.read_bytes())
    for option, ms in zip(schedule["blocks"][0], ("0.090001", "0.07")):
        option["phase_ms"]["1"] = ms
    inputs["schedule"] = pin(tmp_path, "timed", schedule)

    def bind(ms):
        return _bind_case(**dict(inputs, caps=WorkloadCaps(8708, None, None, ms))).binding.problem

    a, b = bind("0.05"), bind("0.0500000000001")
    assert a.plan.scope_digest == b.plan.scope_digest
    assert (a.ticks_per_ms, b.ticks_per_ms) == (1_000_000, 10_000_000_000_000)
    plan = a.plan
    options = plan.blocks[0]
    priced = put("plan", dict(schema="prismaquant.pact_priced_plan.v1", ticks_per_ms=a.ticks_per_ms,
        loss_scale=a.loss_scale, scope_digest=plan.scope_digest, phase_weights=[[1, 1]], tuple_extensions=0,
        blocks=[[dict(asdict(o), needs=list(o.needs)) for o in options]], edges=[], placement=asdict(plan.placement),
        fixed_ids=[], first_use=list(plan.first_use.items()), fixed_wire=0, fixed_resident=[0],
        checkpoint_ticks=[[list(k), v] for k, v in plan.checkpoint_ticks.items()]))
    catalog = put("catalog", dict(scope_digest=plan.scope_digest, groups=["x"], costs=[[8708, 6660]],
                                  candidate_formats=[o.assignment[0][1] for o in options]))
    spec = dict(plan=priced, catalog=catalog, target=6660, config=dict(steps=1), forward_factory=f"{__name__}:_rco_forward")
    factory = Mock(side_effect=_rco_forward)
    monkeypatch.setattr(sys.modules[__name__], "_rco_forward", factory)
    out = tmp_path / "out"

    def run(name, **changes):
        put(name, spec | changes)
        return ["rco", str(tmp_path / name), str(out)]

    wrong = dict(asdict(b.caps), ticks_per_ms=b.ticks_per_ms)
    flags = ["--wire-cap-bytes", "8708", "--latency-cap-ticks", str(b.caps.latency), "--ticks-per-ms", str(b.ticks_per_ms)]
    for args in (run("pinned", caps=put("caps", wrong)), run("inline", caps=wrong), run("flags") + flags):
        with pytest.raises(SystemExit) as error:
            campaign_main(args)
        assert error.value.code == 2 and "caps ticks_per_ms" in capsys.readouterr().err
        assert not out.exists()
    factory.assert_not_called()
    right = dict(asdict(a.caps), ticks_per_ms=a.ticks_per_ms)
    with pytest.raises(SystemExit) as error:
        campaign_main(run("over", caps=right))
    assert error.value.code == 2 and "20000" in capsys.readouterr().err and not out.exists()
    campaign_main(run("exact", caps=dict(right, latency=70_000)))
    assert campaign_json((out / "rco_receipt.json").read_bytes())["repriced_totals"]["workload_ticks"] == 70_000


@contextmanager
def _watch_payloads(monkeypatch, paths):
    import hashlib

    markers = {p.name: p.read_bytes()[-64:] for p in paths}
    hashes, sha256, file_digest = [], hashlib.sha256, hashlib.file_digest

    class ObservedHash:
        def __init__(self, data=b"", **kwargs):
            self.inner = sha256(**kwargs)
            self.update(data)

        def update(self, data):
            raw = bytes(data)
            hashes.extend(name for name, marker in markers.items() if marker in raw)
            self.inner.update(data)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    with monkeypatch.context() as patch:
        patch.setattr(hashlib, "sha256", ObservedHash)
        patch.setattr(hashlib, "file_digest", lambda f, name, **kw:
                      file_digest(f, ObservedHash if name == "sha256" else name, **kw))
        yield hashes


@contextmanager
def _flipped_byte(path):
    mode, raw = path.stat().st_mode, path.read_bytes()
    path.chmod(0o644)
    try:
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        yield
    finally:
        path.write_bytes(raw)
        path.chmod(mode)


def test_native_teacher_binds_offloaded_rows_without_a_second_hash(tmp_path, monkeypatch, put):
    """One CPU and 2 GiB. The loader still verifies content on its own descriptors."""
    from prismaquant import pact_campaign_offload as offload, pact_campaign_probe as probe, streaming_model

    raw, replica = tmp_path / "raw", tmp_path / "prepared"
    config = put("raw/config.json", dict(
        model_type="qwen4_exp_text", architectures=["Qwen4ExpForCausalLM"], vocab_size=32, hidden_size=16,
        num_hidden_layers=2, hc_count=2, hc_lowrank=4, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2, num_experts=2, num_experts_per_tok=1,
        layer_types=["linear_attention", "full_attention"], indexer_n_heads=2, indexer_kv_heads=1,
        indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2, ple_layer_ids=[1], ngram_size=2,
        heads_per_ngram=2, ngram_vocab_size_base=11, make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2])))
    cfg = streaming_model.load_streaming_auto_config(str(raw), str(raw), local_files_only=True, trust_remote_code=False)
    meta = streaming_model.build_streaming_skeleton(cfg, multimodal=False, attn_implementation="eager")
    weights = {k: torch.ones(v.shape, dtype=torch.bfloat16) for k, v in meta.state_dict().items()}
    key, = (k for k in weights if k.endswith("ngram_embedding.weight"))
    weights[key] = torch.arange(weights[key].numel()).reshape_as(weights[key]).bfloat16()
    save_file(weights, raw / "model.safetensors")
    put("raw/" + offload.INDEX, dict(weight_map=dict.fromkeys(weights, "model.safetensors")))
    patterns = ["ngram_embedding"]
    refs = offload.prepare_table_shards(raw, replica, file_backed_tables=patterns)["disk_offload"]
    mapping, files = shared_files(refs, replica, {key: dict(shape=list(weights[key].shape))})
    rows = replica / mapping[key]
    shared = dict(files=files, weight_map=mapping, payload_bytes=weights[key].nbytes,
                  row_binding=read_pin(replica, refs["row_binding"]))
    plan = dict(model=str(replica), tensor_parallel=1, shared_files=shared, file_backed_tables=patterns,
                config_sha256=config["sha256"], index_sha256=file_sha256hex(replica / offload.INDEX))
    spec = dict(source_digest_cache=str(tmp_path / "cache"),
                source_files=put("pins", {p.name: file_sha256hex(p) for p in replica.glob("*.safetensors")}))
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    bind, checked = offload.bind_shared_view, []

    def observe(shared, checkpoint, active, **kwargs):
        with _watch_payloads(monkeypatch, [rows]) as hashes:
            bind(shared, checkpoint, active, **kwargs)
            assert not hashes
        checked.append(checkpoint)

    with _watch_payloads(monkeypatch, [rows]) as hashes:
        assert file_sha256hex(rows) == files[rows.name]["sha256"] and hashes == [rows.name]
    monkeypatch.setattr(offload, "bind_shared_view", observe)

    def check(label, *, reserve_bytes=0):
        assert reserve_bytes <= 2 << 30, label

    def load():
        return probe.native_teacher(plan, spec, tmp_path, tmp_path, device="cpu", reload=True, resource_check=check)

    model, _, _ = load()
    table = model.get_submodule(key.removesuffix(".weight"))
    try:
        assert checked == [replica] and set(table.tensor_names) == {key}
        assert torch.equal(table(torch.tensor([0, 1])), weights[key][:2])
    finally:
        table.close()
    with monkeypatch.context() as patch:
        patch.setattr(os, "statvfs", lambda p: SimpleNamespace(f_flag=0 if p == rows else os.ST_RDONLY))
        with pytest.raises(ValueError, match="read-only"):
            load()
    with monkeypatch.context() as patch:
        patch.setitem(files[rows.name], "sha256", "a" * 64)
        with pytest.raises(ValueError, match="replica shard pins"):
            load()
    with _flipped_byte(replica / "row-binding.json"), pytest.raises(ValueError):
        load()
    data = rows.read_bytes()
    rows.chmod(0o644)
    for bad in (data[:-1], bytes(8) + data[8:]):
        rows.write_bytes(bad)
        with pytest.raises(ValueError, match="size|header|span"):
            bind(shared, replica, mapping, replica_binding=shared["row_binding"])
        with pytest.raises((ValueError, OSError)):
            load()
    rows.write_bytes(data)
    rows.rename(tmp_path / "moved")
    rows.symlink_to(tmp_path / "moved")
    with pytest.raises((OSError, ValueError)):
        load()


def test_internal_offload_rejects_a_changed_table_layout(tmp_path, monkeypatch):
    """One CPU and less than 1 MiB of tensor data."""
    from prismaquant import pact_campaign_offload as offload

    root, body, view = (tmp_path / name for name in ("model", "body", "view"))
    root.mkdir()
    table, weight = root / "table.safetensors", root / "body.safetensors"
    save_file({"table": torch.ones(2, 4, dtype=torch.bfloat16)}, table)
    save_file({"weight": torch.arange(4)}, weight)
    config = write(root, "config.json", b"{}")
    index = write(root, offload.INDEX, codec.encoded(dict(weight_map=dict(weight=weight.name, table=table.name))))
    files = {p.name: file_sha256hex(p) for p in (table, weight)}
    shared = dict(files={table.name: dict(source=str(table), sha256=file_sha256hex(table))},
                  weight_map=dict(table=table.name), payload_bytes=16)
    plan = dict(model=str(root), config_sha256=config["sha256"], index_sha256=index["sha256"],
                fixed_source_bytes=dict(weight=32, table=16), shared_files=shared, tensor_parallel=1)
    spec = dict(plan_inputs=write(tmp_path, "plan", codec.encoded(plan)),
                source_files=write(tmp_path, "files", codec.encoded(files)))
    from prismaquant import pact_campaign_io as io
    sizes = {p.name: p.stat().st_size for p in (table, weight)}
    for i, bad in enumerate((sizes, files | {table.name: True}, files | {table.name: sizes[table.name]})):
        with pytest.raises(ValueError, match="SHA-256 shard digests"):
            body_source(spec | dict(source_files=write(tmp_path, f"bad-{i}", codec.encoded(bad))), tmp_path, body)
    pin = dict(path=weight.name, size=sizes[weight.name])
    assert torch.equal(io.read_tensors(root, pin, allow_size_only=True)["weight"], torch.arange(4))
    with pytest.raises(ValueError, match="names no SHA-256"):
        io.pinned_bytes(root, pin)
    body_source(spec, tmp_path, body)
    spec.update(checkpoint_mounts=file_pin(body / "mounts.json"), shared_proof=file_pin(body / "shared_proof.json"))
    view.mkdir()
    body_view(spec, tmp_path, view)
    assert (view / weight.name).samefile(weight)
    request = spec | dict(body=str(view), body_index=file_pin(view / offload.INDEX, base=view))
    arm_view(request, tmp_path, tmp_path / "arm")
    assert campaign_json((tmp_path / "arm" / offload.INDEX).read_bytes())["metadata"] == {"total_size": 48}
    save_file({"table": torch.ones(4, 2, dtype=torch.bfloat16)}, table)
    with pytest.raises(ValueError, match="shared table layout"):
        arm_view(request, tmp_path, tmp_path / "changed")


def test_internal_shard_layout_fences_shape_offsets_roster_and_generation(tmp_path, monkeypatch):
    """One CPU, one sparse file and less than 1 MiB of resident fixture data."""
    from prismaquant import pact_campaign_offload as offload

    path = tmp_path / "model.safetensors"
    mapping = dict(x=path.name, y=path.name)
    x = dict(dtype="U8", shape=[4], data_offsets=[0, 4])
    y = dict(x, data_offsets=[4, 8])

    def shard(header, size):
        raw = codec.encoded(header)
        with path.open("wb") as stream:
            stream.write(struct.pack("<Q", len(raw)) + raw)
            stream.truncate(stream.tell() + size)

    large = 3 << 30
    shard(dict(x=dict(x, shape=[large], data_offsets=[0, large])), large)
    monkeypatch.setattr(offload, "file_range_sha256hex", lambda *args: pytest.fail("hashed 3 GiB"))
    assert offload._tensor_layout(tmp_path, dict(x=path.name), ["x"]) == {"x": ["U8", [large], large]}
    for header, size in ((dict(x=x, y=y), 7), (dict(x=x, y=y), 9), (dict(x=x), 4),
                         (dict(x=x, y=y, z=dict(x, shape=[0], data_offsets=[8, 8])), 8),
                         (dict(x=x, y=dict(y, dtype="U16")), 8), (dict(x=x, y=dict(y, shape=[5])), 8),
                         (dict(x=x, y=dict(y, data_offsets=[3, 7])), 8),
                         (dict(x=x, y=dict(y, data_offsets=[5, 9])), 9)):
        shard(header, size)
        with pytest.raises(ValueError):
            offload._tensor_layout(tmp_path, mapping, ["x"])
    shard(dict(x=x, y=y), 8)
    with pytest.raises(ValueError, match="size"):
        offload._tensor_layout(tmp_path, mapping, ["x"], {path.name: path.stat().st_size + 1})
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    with pytest.raises((ValueError, OSError)):
        offload._tensor_layout(tmp_path, dict(x=alias.name, y=alias.name), ["x"])
    read = offload.read_descriptor_header

    def replace(*args, **kwargs):
        result = read(*args, **kwargs)
        path.rename(tmp_path / "old")
        shard(dict(x=x, y=y), 8)
        return result

    monkeypatch.setattr(offload, "read_descriptor_header", replace)
    with pytest.raises(ValueError, match="changed during read"):
        offload._tensor_layout(tmp_path, mapping, ["x"])


@pytest.mark.parametrize("copy", [False, True])
def test_internal_pin_and_wire_publication_fence_size_and_generation(tmp_path, monkeypatch, copy):
    """One CPU and under 1 MiB."""
    import errno
    from prismaquant import io_engine
    from prismaquant import pact_campaign_io as io, pact_campaign_offload as offload
    from prismaquant.digests import bytes_sha256hex

    source, target = tmp_path / "wire", tmp_path / "cache"
    raw = b"wire-data"
    source.write_bytes(raw)
    digest = bytes_sha256hex(raw)
    pin = dict(path=source.name, size=len(raw))
    source.chmod(0o444)
    def populate(path):
        with offload._place_source(source, path):
            pass
    with monkeypatch.context() as patch:
        def no_digest(*args):
            pytest.fail("hashed a wire payload")
        patch.setattr(io, "file_digest_sha256hex", no_digest)
        patch.setattr(io, "bytes_sha256hex", no_digest)
        patch.setattr(io_engine.DigestVerifyPool, "verify", no_digest)
        if copy:
            patch.setattr(os, "link", Mock(side_effect=OSError(errno.EXDEV, "cross-device")))
        assert io.pinned_bytes(tmp_path, pin, allow_size_only=True) == raw
        io.publish_wire(target, len(raw), digest, populate, source=source, verify_digests=False)
        assert target.read_bytes() == raw and target.samefile(source) != copy
        with pytest.raises(ValueError, match="size or digest"):
            io.publish_wire(target, len(raw), digest, lambda p: p.write_bytes(raw[:-1]), verify_digests=False)
        assert target.read_bytes() == raw
        with pytest.raises(ValueError, match="size"):
            io.verify_pin(tmp_path, dict(pin, size=len(raw) + 1))
        alias = tmp_path / "alias"
        alias.symlink_to(source)
        with pytest.raises(ValueError, match="symlink"):
            io.pinned_bytes(tmp_path, dict(pin, path=alias.name), allow_size_only=True)
        with pytest.raises(ValueError, match="symlink"):
            io.publish_wire(alias, len(raw), digest, lambda p: p.write_bytes(raw), verify_digests=False)
        with pytest.raises(ValueError, match="changed during read"):
            with io._internal_pin(tmp_path, pin) as (_, handle, _):
                assert handle.read(1) == b"w"
                source.rename(tmp_path / "old")
                source.write_bytes(raw)
    signed = dict(pin, sha256=digest)
    assert io.pinned_bytes(tmp_path, signed) == raw
    source.write_bytes(b"W" + raw[1:])
    for internal in (False, True):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            io.pinned_bytes(tmp_path, signed, allow_size_only=internal)


def test_release_fixed_and_mtp_sources_refuse_one_changed_byte(tmp_path):
    """One CPU and under 1 MiB."""
    from prismaquant import pact_campaign_offload as offload
    from prismaquant.pact_campaign_plan import require_merged_partition
    from prismaquant.digests import bytes_sha256hex

    model, update = tmp_path / "model", tmp_path / "update"
    key = "mtp.a.weight"
    for root in (model, update):
        config = write(root, "config.json", b'{"architectures":[]}')
        save_file({key: torch.arange(4, dtype=torch.uint8)}, root / "model.safetensors")
    path = model / "model.safetensors"
    plan = dict(model=str(model), fixed_source_bytes={key: 4}, config_sha256=config["sha256"], index_sha256=None)
    files = {path.name: file_sha256hex(path)}
    identities, _ = offload.authenticated_fixed_source(plan, files)
    assert identities == {key: ["U8", [4], bytes_sha256hex(bytes(range(4)))]}
    override = dict(directory="update", files=files, revision="a")
    assert offload.mtp_source_identities(plan, tmp_path, override, files, identities)[1] == identities
    part = dict(index=0, path="part", output_sha256=files)
    name = "part-00000-" + path.name
    require_merged_partition(dict(export_identity={}, merged_from=[part]), {name: files[path.name]}, require_digests=True)
    sizes = {path.name: path.stat().st_size}
    manifest = dict(export_identity=dict(options=dict(verify_digests=False)),
                    merged_from=[dict(index=0, path="part", output_sizes=sizes)])
    with pytest.raises(ValueError, match="digest-sealed"):
        require_merged_partition(manifest, {name: sizes[path.name]}, require_digests=True)
    for root in (model, update):
        data = bytearray((root / path.name).read_bytes())
        data[-1] ^= 1
        (root / path.name).write_bytes(data)
    from prismaquant.pact_checkpoint_files import require_fixed_source_identity
    with pytest.raises(ValueError, match="content differs"):
        require_fixed_source_identity(identities, offload.passthrough_identity(model, {key: path.name}, [key]))
    with pytest.raises(ValueError, match="file identity differs"):
        offload.mtp_source_identities(plan, tmp_path, override, files, identities)
    with pytest.raises(ValueError, match="source identity differs"):
        offload.authenticated_fixed_source(plan, files)
    with pytest.raises(ValueError, match="source identity differs"):
        offload.authenticated_fixed_source(plan, sizes)
    with pytest.raises(ValueError, match="shard digests"):
        require_merged_partition(dict(export_identity={}, merged_from=[part]), {name: file_sha256hex(path)}, require_digests=True)


def test_swiglu_gate_bias_source_clamp_and_a8_upgrade(monkeypatch):
    from prismaquant import pact_campaign_probe as probe
    from prismaquant.format_registry import get_format

    monkeypatch.setattr(probe, "STAGE1_TILE_ELEMENTS", 2)
    # Only the first input is quantized. Its first gate hits the upper limit.
    x = torch.nn.functional.pad(torch.tensor([[1., .19, .6234], [.25, 1., .4321]]), (0, 13))
    w = torch.nn.functional.pad(torch.tensor([[1., -4., .75], [.5, .25, -.5]]), (0, 13))
    rendered = w - .125
    gate, up, down = "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
    window = [((n,), x, (matrix,), torch.ones(1, 2, 2)) for n, matrix in
              ((gate, w), (up, torch.eye(2, 16)), (down, torch.eye(2)))]
    fmt = FP4 + "_R512@e2m1_group16_ue4m3_dynamic_t2"
    key = gate, fmt
    dense = {gate: SimpleNamespace(bias=torch.tensor([.2, -.1])), up: SimpleNamespace(bias=torch.tensor([-.3, .4]))}
    part = probe.measure_b2(torch.zeros(1, 2), dense, {key: rendered}, {gate: [fmt]}, {}, 1, windows=[window],
                            swiglu={gate: probe._SwiGLU(up, down, .8)}, decode_always_a16=True,
                            completion_mask=torch.tensor([[False, True]]), shard=range(1), identity="joint")
    def product(rows, weight):
        g = (rows @ weight.T + dense[gate].bias).clamp(max=.8)
        return torch.nn.functional.silu(g) * (x[:, :2] + dense[up].bias).clamp(-.8, .8)
    for table, activation in (("total", fmt), ("a16", None), ("a8", "FP8_E4M3")):
        rows = x.clone()
        if activation:
            rows[:1] = get_format(activation).activation_quantize_dequantize(x[:1])
        change = product(rows, rendered) - product(x, w)
        assert part.terms[table][key][0][1] == pytest.approx(float(change.sum().double().square() / 2), rel=2e-6)
