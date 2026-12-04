"""Execute a single-host vLLM measurement using the campaign's deployment and calibration."""
from collections import defaultdict
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean
import os

from .activation_operators import candidate_format
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_campaign_io import label, pin, read_json, read_pin, require, write
from .pact_campaign_live import worker


def serving_options(plan, spec):
    options = dict(spec.get("engine_options", {}))
    require(options.keys() <= {"max_model_len", "max_num_seqs", "max_num_batched_tokens",
                               "gpu_memory_utilization", "kv_cache_memory_bytes"}, "unknown campaign engine option")
    return dict(options, model=spec["checkpoint"], dtype="bfloat16", enforce_eager=True,
        tensor_parallel_size=plan["tensor_parallel"], distributed_executor_backend="mp" if plan["tensor_parallel"] > 1 else "uni",
        skip_tokenizer_init=True, enable_prefix_caching=False, async_scheduling=False, enable_chunked_prefill=False,
        trust_remote_code=False, **({"engram_config": {"disk_offload": True}} if plan["shared_files"] else {}))


def deployed(plan, topo, manifest):
    """Bind producer module and role names to profile units in producer order."""
    expected = {b["module"]: b["members"] for b in topo["blocks"]}
    source_keys = {v: k for k,v in plan["source_keys"].items()}
    source_keys.update({v["tensor"]: k for k,v in plan["expert_units"].items()})
    modules, assignment = {}, {}
    for native, info in manifest["modules"].items():
        roles = [source_keys[r["tensor"]] for r in info["roles"]]
        grouped = list(dict.fromkeys(roles))
        if native in topo["fixed_wire_manifest"]:
            module = native
        else:
            module, = [m for m, members in expected.items() if members == grouped]
        require(module not in modules, "ambiguous producer module")
        from tessera.serving import scheme
        from tessera.serving.contract import PAYLOAD_FAMILY_BY_ROUTE
        contract = info.get("activation_contract") or scheme.ROUTES[info["family"]]["activation_contract"]
        family = PAYLOAD_FAMILY_BY_ROUTE[info["family"]]
        fmt, = {candidate_format(f"{family}_R{r['q256']}", contract) for r in info["roles"]}
        modules[module] = info | dict(source_module=native, member_order=grouped, format=fmt, contract=contract)
        if module in expected:
            assignment.update(dict.fromkeys(grouped, fmt))
        else:
            require(fmt == topo["fixed_wire_manifest"][module], f"wrong fixed format for {module}")
    require(modules.keys() == expected.keys() | topo["fixed_wire_manifest"].keys(), "incomplete export roster")
    return modules, assignment


def measure(stage, spec, base, output):
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, require_pinned_tessera_runtime
    from .pact_campaign_probe import read_tensors
    from vllm import LLM, SamplingParams
    import torch

    plan = read_pin(base, spec["plan_inputs"])
    topo = read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different measurement topology")
    runtime_pin = load_tessera_serving_runtime_pin()
    require_pinned_tessera_runtime(runtime_pin)
    require(os.environ["TESSERA_GIT"] == runtime_pin.commit and os.environ["TESSERA_SERVE_MODE"] == "resident"
            and spec["image"].endswith("@" + os.environ["PACT_IMAGE_DIGEST"]), "different runtime or serving image")
    runtime = dict(tp=plan["tensor_parallel"], image_digest=os.environ["PACT_IMAGE_DIGEST"],
        execution_mode="eager", tessera_commit=runtime_pin.commit, contract_sha256=runtime_pin.contract_sha256,
        decode_once=os.environ.get("TESSERA_E4M3_DECODE_ONCE", "unset"))
    kind = spec.get("kind")
    is_teacher = stage == "stage4" and kind == "teacher"
    checkpoint = Path(spec["checkpoint"])
    modules, assignment = {}, {}
    manifest_ref = None
    if not is_teacher:
        manifest_path = checkpoint / "tessera_serving_manifest.json"
        manifest_ref = dict(path=manifest_path.name, sha256=spec["manifest_sha256"])
        manifest = read_pin(checkpoint, manifest_ref)
        modules, assignment = deployed(plan, topo, manifest)
        require(assignment == read_pin(base, spec["assignment"]), "deployed assignment differs")
    names = {name: plan["runtime_modules"][name] for name in modules}
    llm = LLM(**serving_options(plan,spec))
    degree = plan["tensor_parallel"]
    require(torch.cuda.device_count() >= degree, "all TP ranks must be on the same host")
    labels = [{m: (f"rank{r}/" if r else "") + f"{v['format']}/{m}" for m,v in modules.items()} for r in range(degree)]
    def call(action, **args):
        return llm.apply_model(partial(worker, action=action, args=args))
    ranks = call("open", names=names, manifests=modules, expected_rank_count=degree, scratch=str(output))
    require(list(ranks) == list(range(degree)), "incomplete or unordered local vLLM ranks")
    def forward(prompts, *, mode, routes):
        call("begin", mode=mode, prompts=prompts, routes=routes)
        generations = llm.generate([dict(prompt_token_ids=p) for p in prompts],
            SamplingParams(temperature=0, max_tokens=1, logprobs=1, detokenize=False, ignore_eos=True), use_tqdm=False)
        return call("finish"), generations
    try:
        if stage == "stage4":
            from .pact_campaign_gold import served_arm
            served_arm(spec, base, output, plan, modules, assignment, runtime, call, forward, labels, manifest_ref)
            return
        ids = read_tensors(base, spec["fit_ids"])["input_ids"]
        traces = read_tensors(base, spec["routing_traces"]) if plan["stacks"] else {}
        require(spec["reps"] >= 8 and spec["isolated_stream_prime_cycles"] > 0 and spec["phases"],
                "missing phase, repetitions or stream prime")
        records = [{} for _ in ranks]
        times = [{} for _ in ranks]
        trials = [[] for _ in ranks]
        by_name = {b["module"]: b for b in topo["blocks"]}
        for phase, coords in spec["phases"].items():
            windows, length = coords["windows"], coords["context_length"]
            require(windows and 0 < length <= ids.shape[1] and min(windows) >= 0 and max(windows) < len(ids),
                    "phase exceeds available calibration windows")
            prompts = ids[windows,:length].tolist()
            routes = {}
            for name in plan["stacks"].keys() & by_name.keys():
                prefix = f"fit.layers.{by_name[name]['layer_index']}."
                routes[name] = [traces[prefix+k][windows,:length].flatten(0,1).tolist() for k in ("topk_ids", "topk_weights")]
            captured, _ = forward(prompts, mode="capture", routes=routes)
            order = captured[0]["order"]
            require(all(row["order"] == order for row in captured), "TP ranks observed different traces")
            rng = Random(f"{spec['seed']}/{spec['arm']}/{phase}")
            draws = [defaultdict(list) for _ in ranks]
            for rep in range(spec["reps"]):
                samples = [dict(A={},B={}) for _ in ranks]
                tasks = [(copy,k) for copy in ("A","B") for k in ("joined","left","isolated")]
                rng.shuffle(tasks)
                for copy, k in tasks:
                    if k == "isolated":
                        shuffled = order.copy()
                        rng.shuffle(shuffled)
                        rows = call("isolate", order=shuffled, cycles=spec["isolated_stream_prime_cycles"])
                    else:
                        rows,_ = forward(prompts, mode="trial", routes=routes)
                    for r,row in enumerate(rows):
                        if k != "isolated":
                            require(row["order"] == order and row["records"] == captured[r]["records"], "unstable native trace")
                        samples[r][copy][k] = row if k == "isolated" else row["joined" if k == "joined" else "elapsed"]
                        if k == "joined":
                            samples[r][copy]["whole"] = row["whole"]
                        if k == "isolated":
                            for m,v in row.items():
                                draws[r][m].append(v)
                for r in ranks:
                    trials[r].append(dict(phase=phase, rep=rep, order=order, **samples[r]))
            for r in ranks:
                records[r][phase] = captured[r]["records"]
                times[r][phase] = {m:dict(mean_ms=mean(values)) for m,values in draws[r].items()}
        inventories = call("inventory", labels=labels)
        wire = {m:info["container_bytes"] for m,info in modules.items()}
        for r in ranks:
            operators = {}
            for m,info in modules.items():
                roles = info["roles"]
                operators[labels[r][m]] = dict(rank=r, modules=[m], structure="routed_moe" if "source_layout" in info else "dense",
                    family=info["format"].split("_R")[0], activation_contract=info["contract"], quantizer=info["contract"],
                    role_order=info["member_order"], role_rows=[p["rows"] for p in roles], columns=info["cols"],
                    reference_rungs=[p["q256"] for p in roles], alias=m,
                    launches={ph:[rr[m]["symbol"],rr[m]["decoder"]] for ph,rr in records[r].items()})
            census = dict(**inventories[r], operators=operators, arm=spec["arm"], checkpoint_manifest_sha256=manifest_ref["sha256"],
                isolated_stream_prime_cycles=spec["isolated_stream_prime_cycles"], placement=spec["placement"],
                wire_container_bytes=wire, isolated=times[r], launch_records=records[r], runtime=runtime)
            if degree > 1:
                frames = spec["rank_frames"][str(r)]
                require(frames.keys() == wire.keys(), "incomplete rank frame roster")
                for ref in frames.values():
                    require(file_sha256hex(pin(base,ref).path) == ref["sha256"], "rank frame digest differs")
                census["rank_wire_bytes"] = {m:pin(base,ref).path.stat().st_size for m,ref in frames.items()}
            write(output,f"census-rank-{r}.json",codec.encoded(census))
            write(output,f"trials-rank-{r}.json",codec.encoded(trials[r]))
    finally:
        call("close")
