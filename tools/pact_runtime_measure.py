"""Measure vLLM workers against the campaign deployment and calibration."""
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean
import os

from prismaquant.pact_campaign_plan import (
    deployed, dispatched_modules, is_output_head, local_geometry, merged_file_binding, require_export_damping,
    require_export_window_source, require_launch_geometry, require_tessera_plan,
)
from prismaquant.campaign_container_spec import (
    NATIVE_LIBRARY_RECORD_ENV,
    TESSERA_BUILT_SHA256_ENV,
    TESSERA_CONTRACT_TARGET,
    TESSERA_IMAGE_COMMIT,
    TESSERA_LOAD_BUILT_ENV,
    TESSERA_LOAD_BUILT_TARGET,
    verify_built_extensions_bank,
)
from prismaquant.pact_campaign_io import captured_trace, pinned_campaign_contract, readonly_files, require_export_image, require_plan_serving_image
from prismaquant.pact_campaign_io import require_spark_host, runtime_result, serve_runtime_request, serving_cell_code
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import measured_environment, campaign_label, pin, read_pin, require, source_model_config, write
from prismaquant.pact_campaign_roles import validate_serving_targets
from prismaquant.pact_campaign_ranks import campaign_rank_count, require_collective_bytes, require_expert_ranks
from tools.pact_runtime_live import TraceIndex, live_probe_worker, worker_action


def launch_agreement(contract, scope, op, phase, fmt, record, image, *, measured=False, m=None, cells=None):
    from prismaquant.pact_campaign_io import evidence_admitted_cells
    from tessera.serving import scheme
    from tessera.export_serving import PAYLOAD_FAMILY_BY_ROUTE, cell_covers_rung
    from tessera.serving.contract import cell_executes, cell_matches_runtime, cell_residency_modes

    route = next(r for r, family in PAYLOAD_FAMILY_BY_ROUTE.items() if family == op.family)
    regime = scheme.regime_of_m(scope.phases[phase].M if m is None else m)
    pair = record["symbol"], record["decoder"]
    require(op.launches[phase] == pair and record["state"] == "served" and record["reason"] is None,
            f"unserved or different launch for {phase}/{fmt}")
    allowed = scheme.launch_pairs(route, structure=op.structure, mode="resident", regime=regime, include_experimental=True)
    require(pair in allowed or (op.structure == "routed_moe" and (scheme.moe_census_symbol_base(pair[0]), pair[1]) in allowed),
            f"dispatcher differs at {phase}/{fmt}")
    definition = next(f for f in contract["formats"] if f["family"] == op.family)
    rung, = set(op.reference_rungs)
    if cells is None:
        cells = evidence_admitted_cells(contract)
    graph_mode = getattr(scope, "graph_mode", "none")
    matched = [c["id"] for c in cells
               if c["platform"] == record["platform"] and (c["structure"], c["family"], c["regime"]) == (op.structure, op.family, regime)
               and cell_matches_runtime(c, image=image, execution_mode=scope.execution_mode,
                                        activation_contract=op.activation_contract, graph_mode=graph_mode)
               and "resident" in cell_residency_modes(c) and not c.get("predicates")
               and cell_covers_rung(c, rung, definition)
               and ("@" not in fmt or c.get("activation_contract") == op.activation_contract)
               and pair in cell_executes(c, q256=rung, entry=definition)]
    result = dict(current_dispatcher_supported=True, strict_qualified_cell_match=bool(matched), cell_ids=matched)
    if measured:
        from tessera.serving.census import cell_launch_agreement

        name, = op.modules
        agreement, problems = cell_launch_agreement(
            {phase: {name: record}}, cells=cells, formats=contract["formats"], phase_regimes={phase: regime},
            platform=record["platform"], rungs_by_module={name: rung}, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
            structure=op.structure, runtime_image=image, execution_mode=scope.execution_mode,
            activation_contract=op.activation_contract, graph_mode=graph_mode,
            symbol_alias=scheme.moe_census_symbol_base if op.structure == "routed_moe" else None)
        result.update(agreement=agreement, problems=problems, platform=record["platform"], raw_launch=pair,
                      match_mode="literal_image_and_routed_alias" if op.structure == "routed_moe" else "literal_image_and_launch")
    return result


def capture_price_checks(contract, census, modules, plan, image):
    from dataclasses import replace
    from types import SimpleNamespace
    from prismaquant.commingling_receipt import OperatorScope
    from prismaquant.pact_campaign_io import evidence_admitted_cells

    scope = SimpleNamespace(execution_mode=census["runtime"]["execution_mode"],
                            graph_mode=census["runtime"].get("graph_mode", "none"))
    cells = evidence_admitted_cells(contract)
    checks = {}
    for key, raw in census["operators"].items():
        op = OperatorScope.parse(raw)
        name, = op.modules
        for phase, records in census["launch_records"].items():
            coords = census["measurement"]["phases"][phase]
            batch = len(coords["windows"])
            m = batch if is_output_head(modules[name], plan) else batch * coords["context_length"]
            for q, fmt in set(zip(op.reference_rungs, op.formats)):
                match = launch_agreement(contract, scope, replace(op, reference_rungs=(q,)), phase, fmt,
                                         records[name], image, measured=True, m=m, cells=cells)
                checks.setdefault(key, {}).setdefault(phase, {})[fmt] = match
    return checks


def replay_price_census(request):
    """Recheck captures that predate stored launch verdicts inside their serving image."""
    from prismaquant.pact_campaign_prices import assemble_prices
    from tools.pact_runtime_scales import operative_scales
    assemble_prices(request["spec"], Path(request["base"]), Path(request["output"]),
                    launch_agreement, operative_scales, replay_recipe=request.get("replay_recipe"))


def is_compiled_decode_phase(graph_mode, *, batch_size, context_length):
    """True when a phase is single-token decode (M == batch_size) under full_replay CUDA graphs."""
    return graph_mode == "full_replay" and context_length == 1 and batch_size >= 1


def serving_execution_scope(plan, spec):
    """Resolve fail-closed (execution_mode, graph_mode, forward_compiled, enforce_eager, compilation_config)."""
    pinned_mode = plan.get("execution_mode")
    spec_mode = spec.get("execution_mode")
    require(pinned_mode is None or spec_mode in (None, pinned_mode), "execution_mode differs from the plan")
    execution_mode = pinned_mode if spec_mode is None else spec_mode
    if execution_mode is None:
        execution_mode = "eager"
    require(execution_mode in ("eager", "compiled"), f"unsupported execution_mode {execution_mode!r}")

    pinned_graph = plan.get("graph_mode")
    spec_graph = spec.get("graph_mode")
    require(pinned_graph is None or spec_graph in (None, pinned_graph), "graph_mode differs from the plan")
    graph_mode = pinned_graph if spec_graph is None else spec_graph
    if graph_mode is None:
        graph_mode = "none"
    require(graph_mode in ("none", "full_replay"), f"unsupported graph_mode {graph_mode!r}")

    pinned_opts = plan.get("engine_options", {})
    merged_opts = pinned_opts | spec.get("engine_options", {})
    require(all(merged_opts[k] == v for k, v in pinned_opts.items()), "engine option differs from the plan")
    compilation_config = merged_opts.get("compilation_config")
    explicit_eager = merged_opts.get("enforce_eager")

    if execution_mode == "eager":
        require(graph_mode == "none", "eager execution_mode requires graph_mode='none'")
        require(compilation_config is None and (explicit_eager is None or explicit_eager is True),
                "eager execution_mode refuses compilation_config or enforce_eager=False")
        return "eager", "none", False, True, None

    require(graph_mode == "full_replay",
            f"compiled execution_mode requires graph_mode='full_replay', got {graph_mode!r}")
    require(isinstance(compilation_config, dict) and bool(compilation_config)
            and (explicit_eager is None or explicit_eager is False),
            "compiled execution_mode requires an explicit compilation_config dict and enforce_eager=False")
    comp_mode = compilation_config.get("mode")
    require(comp_mode == "NONE",
            f"compiled full_replay requires compilation_config mode='NONE', got {comp_mode!r}")
    cg_mode = compilation_config.get("cudagraph_mode")
    require(cg_mode == "FULL_DECODE_ONLY",
            f"compiled full_replay requires cudagraph_mode='FULL_DECODE_ONLY', got {cg_mode!r}")
    return "compiled", graph_mode, False, False, compilation_config


def serving_options(plan, spec):
    _, _, _, enforce_eager, _ = serving_execution_scope(plan, spec)
    pinned = plan.get("engine_options", {})
    options = pinned | spec.get("engine_options", {})
    require(all(options[k] == v for k, v in pinned.items()), "engine option differs from the plan")
    require(options.setdefault("load_format", "safetensors") == "safetensors", "campaign requires the safetensors loader")
    degree = campaign_rank_count(plan, spec)
    ep = plan.get("expert_parallel", 1)
    world = os.environ.get("WORLD_SIZE")
    require(world is None or world == str(degree), "launcher world size differs from plan")
    executor = "mp" if degree > 1 else "uni"
    parallel = set()
    if degree > 1 and (ep > 1 or world is not None or options.get("distributed_executor_backend") == "external_launcher"):
        executor = "external_launcher"
        parallel.add("distributed_executor_backend")
        require(options.get("distributed_executor_backend", executor) == executor, "expected external_launcher")
    if ep > 1:
        parallel.update(("enable_expert_parallel", "data_parallel_size", "expert_placement_strategy"))
        require(plan.get("stacks") and options.get("enable_expert_parallel") is True
                and type(options.setdefault("data_parallel_size", ep)) is int and options["data_parallel_size"] == ep
                and options.get("expert_placement_strategy", "linear") ==
                    pinned.get("expert_placement_strategy", "linear") in ("linear", "round_robin"),
                "EP requires enable_expert_parallel and one external launcher process per rank")
    require(options.keys() <= parallel | {"max_model_len", "max_num_seqs", "max_num_batched_tokens",
                               "gpu_memory_utilization", "kv_cache_memory_bytes", "language_model_only",
                               "moe_backend", "load_format", "safetensors_load_strategy",
                               "compilation_config", "enforce_eager"}, "unknown campaign engine option")
    return dict(options, model=spec["checkpoint"], dtype="bfloat16", enforce_eager=enforce_eager,
        tensor_parallel_size=plan["tensor_parallel"], distributed_executor_backend=executor,
        skip_tokenizer_init=True, enable_prefix_caching=False, async_scheduling=False, enable_chunked_prefill=False,
        trust_remote_code=False, **({"engram_config": {"disk_offload": True}} if plan["shared_files"] else {}))


def _expert_inventory(probe, stacks):
    import socket
    from vllm.distributed import get_dp_group, get_tp_group, get_world_group

    world, tp, ep = get_world_group(), get_tp_group(), get_dp_group()
    campaign_rank_count(dict(tensor_parallel=tp.world_size, expert_parallel=ep.world_size, world_size=world.world_size))
    require(all(type(g.rank_in_group) is int and 0 <= g.rank_in_group < g.world_size for g in (tp, ep))
            and type(world.rank) is int and world.rank == ep.rank_in_group * tp.world_size + tp.rank_in_group,
            "invalid EP worker coordinates")
    local, roster, named = {}, {}, None
    for name, runtime in stacks.items():
        module = probe.live.get(name)
        if module is None:  # A resident teacher dispatches no Tessera operator: find the stack as LiveProbe does.
            named = named or dict(probe.model.named_modules())
            module = next((named[k] for k in (runtime + ".routed_experts", runtime)
                           if getattr(named.get(k), "expert_map", None) is not None), None)
        mapping = getattr(module, "expert_map", None)
        require(mapping is not None, f"missing live expert map at {name}")
        slots = mapping.tolist()
        require(len(slots) == module.global_num_experts
                and all(type(n) is int and n >= -1 for n in slots), f"invalid live expert map at {name}")
        owned = sorted((slot, i) for i, slot in enumerate(slots) if slot >= 0)
        require([slot for slot, _ in owned] == list(range(len(owned))), f"invalid local expert slots at {name}")
        roster[name] = list(range(len(slots)))
        local[name] = [i for _, i in owned]
    return dict(world_rank=world.rank, world_size=world.world_size, tp_size=tp.world_size, ep_size=ep.world_size,
                tp_rank=tp.rank_in_group, ep_rank=ep.rank_in_group, host=socket.gethostname(),
                global_expert_order=roster, local_expert_ids=local, local_expert_map_sha256=codec.sha256(local))


def _ep_worker(model, request, stacks):
    from vllm.distributed import get_world_group
    from prismaquant.pact_campaign_io import runtime_reply

    world = get_world_group()
    action, args = request["action"], request["args"]

    def execute():
        if action == "open":
            scratch = Path(args["scratch"]) / f"worker-{world.rank}"
            scratch.mkdir(parents=True, exist_ok=True)
            worker_action(model, action, dict(args, scratch=str(scratch)))
            probe = model._prismaquant_pact_probe
            probe.rank = world.rank
            return _expert_inventory(probe, stacks)
        if action == "close" and not hasattr(model, "_prismaquant_pact_probe"):
            return
        result = worker_action(model, action, args)
        if action == "inventory":
            probe = model._prismaquant_pact_probe
            result.update(_expert_inventory(probe, stacks), peak_memory_bytes=probe.torch.cuda.max_memory_allocated())
            if (traffic := getattr(model, "collective_bytes", None)) is not None:
                result["collective_bytes"] = require_collective_bytes(traffic)
        return result

    return runtime_reply(dict(request, rank=world.rank), execute)


def _worker_replies(llm, plan, request, group=None, locations=None):
    """External launchers return one local result each. Bind the gather to this exact call."""
    degree = campaign_rank_count(plan)
    worker = live_probe_worker
    expert = plan.get("expert_parallel", 1) > 1
    if group is not None:
        import torch.distributed as dist
        require(type(group.world_size) is int and group.world_size == degree, "different live world size")
        if plan.get("stacks"):
            require_tessera_plan(plan, "runtime measurement")
        if expert:
            require(plan.get("stacks"), "EP requires a routed stack")
            worker = partial(_ep_worker, stacks={name: plan["runtime_modules"][name] for name in plan["stacks"]})
        if request["action"] in ("begin", "isolate"):
            dist.barrier(group=group.cpu_group)
    replies = llm.apply_model(partial(worker, request=request))
    if group is not None:
        require(len(replies) == 1, "external launcher must own one worker")
        local, replies = replies[0], [None] * degree
        dist.all_gather_object(replies, local, group=group.cpu_group)
    require(len(replies) == degree, "incomplete live worker replies")
    def expected(rank):
        bound = dict(request, rank=rank)
        if locations is not None and request["action"] in ("open", "logits"):
            # Each worker receives its own staging path. Bind the same window on every rank.
            args, root = request["args"], locations[rank][1]
            bound["args"] = (dict(args, scratch=root) if request["action"] == "open" else
                             dict(args, destination=str(Path(root) / Path(args["destination"]).name)))
        return codec.sha256(bound)

    rows = [runtime_result(expected(r), reply) for r, reply in enumerate(replies)]
    if expert and request["action"] in ("open", "inventory"):
        require_expert_ranks(plan, rows)
    return rows


def measurement_manifest(checkpoint, digest, archive):
    from prismaquant.pact_campaign_io import campaign_json, pinned_bytes
    name = "tessera_serving_manifest.json"
    ref = dict(path=name, sha256=digest)
    raw = pinned_bytes(checkpoint, ref)
    return campaign_json(raw), write(archive, name, raw) if archive is not None else ref


def require_forward_geometry(rows, modules, prompts, plan):
    tokens = sum(map(len, prompts))
    for row in rows:
        for name, record in row["records"].items():
            info = modules[name]
            head = is_output_head(info, plan)
            require(not head or record.get("kind") == "dense", f"wrong native launch kind for output head {name}")
            require_launch_geometry(name, info, record, len(prompts) if head else tokens)


def serving_identity(plan, image):
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, require_pinned_tessera_runtime

    digest = os.environ.get("PACT_IMAGE_DIGEST")
    require(digest and image.endswith("@" + digest) and os.environ.get("TESSERA_SERVE_MODE") == "resident",
            "different serving image or TESSERA_SERVE_MODE")
    readonly_files([TESSERA_CONTRACT_TARGET])
    raw = TESSERA_CONTRACT_TARGET.read_bytes()
    contract = pinned_campaign_contract(raw)
    commit, source = serving_cell_code(require_plan_serving_image(plan, image, contract=contract))
    pin = load_tessera_serving_runtime_pin()
    identity = dict(image_digest=digest, contract_sha256=pin.contract_sha256, tessera_commit=commit or pin.commit)
    if source:
        from tessera.serving.source_identity import serving_source_sha256

        try:
            live_commit = TESSERA_IMAGE_COMMIT.read_text().strip()
        except OSError:
            live_commit = None
        require(live_commit == commit, "different Tessera serving commit")
        live_source = serving_source_sha256()
        require(live_source == source, "different Tessera serving source digest")
        identity["serving_source_sha256"] = live_source
    else:
        require_pinned_tessera_runtime(pin)
        require(os.environ.get("TESSERA_GIT") == pin.commit, "different Tessera serving commit")
    return identity, contract, raw


@contextmanager
def _vllm_apply_model_serialization():
    """Allow vLLM V1 IPC to serialize local apply_model probe callables inside the container."""
    key = "VLLM_ALLOW_INSECURE_SERIALIZATION"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def measure_arm(stage, spec, base, output):
    if stage == "stage4" and spec.get("kind") == "teacher":
        from prismaquant.pact_campaign_gold import TEACHER_REFERENCE_STREAMED, _reference_mode, streamed_teacher_arm
        # A streamed teacher reads the source layer by layer and starts no vLLM engine.
        if _reference_mode(read_pin(base, spec["plan_inputs"]), spec) == TEACHER_REFERENCE_STREAMED:
            require_spark_host()
            return streamed_teacher_arm(spec, base, output)
    with _vllm_apply_model_serialization():
        return _measure_arm(stage, spec, base, output)


def _verify_built_extensions_in_container(stage, spec, plan, identity, contract, torch):
    """Verify TESSERA_LOAD_BUILT bank inside the container before LLM startup (eliminates host TOCTOU, #5973)."""
    import platform
    from tessera.serving import backend as serving_backend
    from tessera.serving.source_identity import serving_source_sha256

    spec_built = spec.get("built_extensions")
    env_built = (spec.get("environment") or {}).get("serving", {}).get("built_extensions")
    plan_built = (plan.get("environment") or {}).get("serving", {}).get("built_extensions")
    declared = spec_built or env_built or plan_built
    for other in (spec_built, env_built, plan_built):
        if other is not None and declared is not None:
            require(other == declared, "built_extensions pin differs between plan, environment, and job spec")
    load_env = os.environ.get(TESSERA_LOAD_BUILT_ENV)
    sha_env = os.environ.get(TESSERA_BUILT_SHA256_ENV)
    if declared is None and load_env is None and sha_env is None:
        return None, None
    require(load_env == str(TESSERA_LOAD_BUILT_TARGET),
            f"{TESSERA_LOAD_BUILT_ENV} must equal {TESSERA_LOAD_BUILT_TARGET} for banked runs")
    require(bool(sha_env) and (declared is None or sha_env == declared.get("build_json_sha256")),
            f"{TESSERA_BUILT_SHA256_ENV} is missing or differs from the declared built_extensions pin")
    rec_env = os.environ.get(NATIVE_LIBRARY_RECORD_ENV)
    rec_dir = Path(rec_env).resolve(strict=True) if rec_env else None
    bank_root = TESSERA_LOAD_BUILT_TARGET.resolve(strict=True)
    require(rec_dir is not None and rec_dir.is_dir() and not rec_dir.is_relative_to(bank_root),
            f"{NATIVE_LIBRARY_RECORD_ENV} must name an existing directory outside {TESSERA_LOAD_BUILT_TARGET}")
    required_names = frozenset(
        row["module_name_prefix"]
        for row in contract["native_extensions"]
        if not row["module_name_prefix"].endswith("_")
    )
    readonly_files([bank_root / "build.json", *(bank_root / name / f"{name}.so" for name in sorted(required_names))])
    live_pkgs = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda or ""}
    _root, _raw, doc, _so_bytes = verify_built_extensions_bank(
        stage, str(bank_root), sha_env,
        image_digest=identity["image_digest"],
        contract_sha256=identity["contract_sha256"],
        tessera_commit=identity["tessera_commit"],
        serving_source_sha256=identity.get("serving_source_sha256") or serving_source_sha256(),
        platform_token=serving_backend.probed_platform_token(torch=torch),
        packages=live_pkgs,
        required_names=required_names,
    )
    expected_so = {f"{row['name']}.so": row["library_so_sha256"] for row in doc["libraries"]}
    return sha_env, expected_so


def _verify_loaded_bank_records(bank_sha256, expected_so, extensions_by_rank):
    """Confirm every mapped bank .so matches build.json and has a PASS audit record in NATIVE_LIBRARY_RECORD_DIR."""
    import json

    for by_file in extensions_by_rank:
        for filename, digest in by_file.items():
            require(filename in expected_so and expected_so[filename] == digest,
                    f"mapped native extension {filename} differs from pinned built extension bank")
    rec_dir = Path(os.environ[NATIVE_LIBRARY_RECORD_ENV])
    passed = {}
    for path in sorted(rec_dir.glob("pid-*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            require(row.get("identity_check") == "PASS" and row.get("build_json_sha256") == bank_sha256,
                    f"NATIVE_LIBRARY_RECORD_DIR check failed for {row.get('name')!r}")
            passed[f"{row['name']}.so"] = row["sha256"]
    for by_file in extensions_by_rank:
        for filename, digest in by_file.items():
            require(passed.get(filename) == digest,
                    f"missing PASS load_built audit record for {filename}")


def _measure_arm(stage, spec, base, output):
    require_spark_host()
    plan = read_pin(base, spec["plan_inputs"])
    identity, contract, contract_raw = serving_identity(plan, spec["image"])
    measured_environment(plan, spec, "serving", upgrade=True, contract=contract)
    from prismaquant.pact_campaign_probe import read_tensors
    import torch

    bank_sha256, expected_bank_so = _verify_built_extensions_in_container(stage, spec, plan, identity, contract, torch)

    topo = read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different measurement topology")
    trace = captured_trace(plan, spec, base) if stage == "stage2" and plan["stacks"] else None
    execution_mode, graph_mode, forward_compiled, _, _ = serving_execution_scope(plan, spec)
    options = serving_options(plan, spec)
    decode_once = os.environ.get("TESSERA_E4M3_DECODE_ONCE", "unset")
    require(execution_mode != "compiled" or decode_once != "1",
            "TESSERA_E4M3_DECODE_ONCE=1 is unsupported under compiled execution_mode")
    flag_names = ("TESSERA_DENSE_FUSED", "TESSERA_FUSED_E4M3_MMA", "VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_PLUGINS")
    if execution_mode == "compiled":
        flag_names = (*flag_names, "VLLM_USE_BREAKABLE_CUDAGRAPH")
    flags = {k: os.environ.get(k, "unset") for k in flag_names}
    flags["engine_options"] = codec.encoded({k: v for k, v in options.items() if k != "model"}).decode()
    from importlib.metadata import version
    runtime = dict(**identity, packages={k:version(k) for k in ("vllm", "torch", "transformers")}, flags=flags, tp=plan["tensor_parallel"],
        execution_mode=execution_mode, decode_once=decode_once)
    degree = campaign_rank_count(plan, topo)
    ep = plan.get("expert_parallel", 1)
    if ep > 1:
        runtime.update(ep=ep, ep_size=ep, world_size=degree)
    if bank_sha256 is not None:
        runtime["built_extensions_sha256"] = bank_sha256
    if graph_mode != "none":
        runtime["graph_mode"] = graph_mode
    if forward_compiled:
        runtime["forward_compiled"] = True
    kind = spec.get("kind")
    is_teacher = stage == "stage4" and kind == "teacher"
    checkpoint = Path(spec["checkpoint"])
    from tessera.checkpoint_identity import SourceSnapshot
    from tessera.source_digest_cache import SourceDigestCache
    snapshot = SourceSnapshot(checkpoint, SourceDigestCache.fingerprint)
    from prismaquant.pact_campaign_io import loader_inventory
    loader_files = loader_inventory(checkpoint, snapshot=snapshot, readonly=True)
    snapshot.watch(checkpoint/"config.json")
    modules, assignment, dispatched = {}, {}, {}
    expected_order = None
    manifest_ref = None
    scales = {}
    if stage == "stage4":
        from prismaquant.pact_campaign_gold import plan_bound_spec, serving_ranks, stage4_scope
        # A plan-bound teacher serves the plan before Stage 2. Each other arm splits the Stage 2 world as its plan does.
        scope = None if plan_bound_spec(spec) else stage4_scope(spec, base)
        serving_ranks(scope, plan)
    if is_teacher:
        from tessera.checkpoint_identity import source_identity
        from prismaquant.pact_campaign_io import bind_source
        from prismaquant.pact_campaign_offload import bind_teacher_view
        original = Path(plan["model"])
        original_snapshot = SourceSnapshot(original, SourceDigestCache.fingerprint)
        source = source_identity(original, snapshot=original_snapshot)
        bind_source(plan, source, read_pin(base, spec["source_files"]))
        if plan["shared_files"]:
            bind_teacher_view(plan, checkpoint, source["files"])
            original_snapshot.require_unchanged()
        else:
            require(checkpoint.samefile(plan["model"]), "teacher differs from authenticated source")
    else:
        from prismaquant.pact_campaign_offload import bind_export
        binding = read_pin(base, spec["export_binding"])
        require(binding["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                and binding["source_files_sha256"] == spec["source_files"]["sha256"]
                and binding["manifest_sha256"] == spec["manifest_sha256"], "different body export binding")
        manifest_path = checkpoint / "tessera_serving_manifest.json"
        readonly_files([manifest_path])
        snapshot.watch(manifest_path)
        manifest, manifest_ref = measurement_manifest(checkpoint, spec["manifest_sha256"], output if stage == "stage4" else None)
        require_export_image(binding, plan, spec["image"], manifest)
        require_export_damping(plan, manifest, spec)
        require_export_window_source(plan, manifest, spec)
        config = read_pin(checkpoint, dict(path="config.json", sha256=binding["config_sha256"]))
        quantization = config.pop("quantization_config")
        require(codec.encoded(config) == codec.encoded(source_model_config(plan)),
                "export changed the source configuration")
        # A Stage 4 arm serves the deployment topology that its Stage 3 prices declared.
        priced = read_pin(base, spec["prices"]).get("unified_memory") if "prices" in spec else None
        modules, assignment = deployed(plan, topo, manifest, config=config, contract=contract, unified_memory=priced,
                                      files=merged_file_binding(manifest, binding["files"], checkpoint))
        emb = plan.get("embedding", {})
        if "formats" in emb and assignment[emb["owner"]] in ("BF16", "BF16_HOST"):
            require(emb["owner"] in quantization["ignore"], "stock embedding missing from ignore")
        # The embedding and MTP sidecars have no block operator, so they have no label, launch record or scale here.
        dispatched = dispatched_modules(plan, modules)
        validate_serving_targets(
            quantization, manifest["modules"], architectures=config.get("architectures"), contract=contract,
        )
        if stage == "stage2":
            from prismaquant.pact_campaign_jobs import stage2_placement

            _, expected_order = stage2_placement(spec, base, topo, assignment, spec.get("arm", "Stage 2"))
        if stage == "stage4" and kind == "uniform":
            formats = {f for n, f in assignment.items() if n != emb.get("owner")}
            require(len(formats | {info["format"] for info in dispatched.values()}) == 1
                    and ("formats" not in emb or assignment[emb["owner"]] == emb["reference_format"]),
                    "uniform control requires one exact format and the reference lookup")
        rank_frames = bind_export(checkpoint, plan, binding, modules=modules, campaign=spec)
        if stage == "stage4" and rank_frames:
            prices = read_pin(base, spec["prices"])
            for rank, modules_on_rank in enumerate(rank_frames):
                for module, frames in modules_on_rank.items():
                    label = f"{modules[module]['format']}/{module}"
                    require(sum(row["bytes"] for row in frames.values()) == prices["rank_wire_bytes"][label][str(rank)],
                            f"served rank frame size differs for rank {rank}/{module}")
        from tools.pact_runtime_scales import checkpoint_scales
        scales = checkpoint_scales(checkpoint, loader_files, dispatched)
        require(assignment == read_pin(base, spec["assignment"]), "deployed assignment differs")
    for name, info in dispatched.items():
        info["fixed"] = name in topo["fixed_wire_manifest"]
        info["local_role_rows"], info["local_shape"] = local_geometry(info, plan)
    if dispatched:
        require_tessera_plan(plan, "runtime measurement")
    names = {name: plan["runtime_modules"][name] for name in dispatched}
    gather = None if is_teacher or emb.get("owner") not in modules else emb["runtime_module"]
    snapshot.require_unchanged()
    from vllm import LLM, SamplingParams

    llm = LLM(**options)
    snapshot.require_unchanged()
    group = None
    locations = None
    if options["distributed_executor_backend"] == "external_launcher":
        import torch.distributed as dist
        from vllm.distributed import get_world_group
        group = get_world_group()
        require(group.world_size == degree, "different live world size")
        locations = [None] * degree
        dist.all_gather_object(locations, (str(base), str(output)), group=group.cpu_group)
    else:
        require(torch.cuda.device_count() >= degree, "all TP ranks must be on the same host")
    from prismaquant.pact_campaign_gold import dispatch_labels
    labels = dispatch_labels({m:v["format"] for m,v in dispatched.items()}, degree)
    sequence = 0
    campaign = codec.sha256(dict(stage=stage, spec=spec, locations=locations or [(str(base), str(output))], runtime=runtime))
    extension_patterns = [row["filename_glob"] for row in contract["native_extensions"]]
    def call(action, **args):
        nonlocal sequence
        sequence += 1
        if action == "extensions":
            args["patterns"] = extension_patterns
        request = dict(campaign_sha256=campaign, sequence=sequence, action=action, args=args)
        return _worker_replies(llm, plan, request, group, locations)
    from prismaquant.pact_campaign_io import campaign_json
    config = campaign_json((checkpoint/"config.json").read_bytes())
    text_config = config.get("text_config", config)
    rope = text_config.get("rope_parameters") or text_config.get("rope_scaling") or {}
    channels = len(rope["mrope_section"]) if "mrope_section" in rope else 1
    ranks = range(degree)
    def forward(prompts, *, mode, routes=None, stop_after=None):
        call("begin", mode=mode, prompts=prompts, routes=routes, stop_after=stop_after)
        max_tokens = 2 if mode == "graph_whole" else 1
        generations = llm.generate([dict(prompt_token_ids=p) for p in prompts],
            SamplingParams(temperature=0, max_tokens=max_tokens, logprobs=1, detokenize=False, ignore_eos=True), use_tqdm=False)
        rows = call("finish")
        if mode != "graph_whole":
            require_forward_geometry(rows, modules, prompts, plan)
        return rows, generations
    failed = False
    try:
        opened = call("open", names=names, manifests=dispatched, expected_rank_count=plan["tensor_parallel"],
                      scratch=str(output), position_channels=channels, embedding=gather)
        if ep == 1:
            require(opened == list(ranks), "incomplete or unordered vLLM ranks")
        if stage == "stage4":
            from prismaquant.pact_campaign_gold import served_arm
            served_arm(spec, base, output, plan, modules, assignment, runtime, call, forward,
                       labels, manifest_ref, scope, scales, contract_raw=contract_raw, publish=group is None or group.rank == 0)
            if bank_sha256 is not None and not is_teacher:
                _verify_loaded_bank_records(bank_sha256, expected_bank_so, call("extensions"))
            return
        split = "gate" if spec["placement"]["layout"] == "alternating" else "fit"
        ids_ref = spec[split+"_ids"]
        ids = read_tensors(base, ids_ref)["input_ids"]
        from prismaquant.pact_campaign_io import require_trace_pair, trace_digests
        require_trace_pair(spec, base, plan=plan, **{split: ids})
        measurement = dict(source_files_sha256=spec["source_files"]["sha256"], split=split, ids_sha256=ids_ref["sha256"], routing_sha256=trace["sha256"] if trace else None,
            plan_inputs_sha256=spec["plan_inputs"]["sha256"], phases=spec["phases"], reps=spec["reps"])
        measurement.update(trace_digests(spec))
        if "source_token_spans" in spec:
            measurement["source_token_spans_sha256"] = spec["source_token_spans"]["sha256"]
        if expected_order is not None:
            measurement["execution_order_sha256"] = spec["placement"]["execution_order"]["sha256"]
        if "environment" in spec:
            measurement["environment"] = spec["environment"]
        if trace:
            measurement["route_capture_sha256"] = spec["route_capture"]["sha256"]
        traces = read_tensors(base, trace) if trace else {}
        require(spec["reps"] >= 8 and spec["isolated_stream_prime_cycles"] > 0 and spec["phases"],
                "missing phase, repetitions or stream prime")
        records = [{} for _ in ranks]
        times = [{} for _ in ranks]
        trials = [[] for _ in ranks]
        for phase, coords in spec["phases"].items():
            windows, length = coords["windows"], coords["context_length"]
            require(windows and 0 < length <= ids.shape[1] and min(windows) >= 0 and max(windows) < len(ids),
                    "phase exceeds available calibration windows")
            prompts = ids[windows,:length].tolist()
            routes = {}
            for name, layout in plan["stacks"].items():
                prefix = f"{split}.layers.{layout['layer']}."
                routes[name] = [traces[prefix+k][windows,:length].flatten(0,1).tolist() for k in ("topk_ids", "topk_weights")]
            captured, _ = forward(prompts, mode="capture", routes=routes)
            order = captured[0]["order"]
            require(expected_order in (None, tuple(order)) and all(row["order"] == order for row in captured),
                    "execution order differs from bootstrap or across workers")
            trace_index = TraceIndex(order)
            rng = Random(f"{spec['seed']}/{spec['arm']}/{phase}")
            draws = [defaultdict(list) for _ in ranks]
            compiled_decode = is_compiled_decode_phase(graph_mode, batch_size=len(windows), context_length=length)
            if compiled_decode and "max_num_seqs" in options:
                require(len(windows) <= options["max_num_seqs"],
                        "compiled decode batch_size exceeds max_num_seqs")
            for rep in range(spec["reps"]):
                samples = [{side: ({} if compiled_decode else {"left": {}}) for side in ("A", "B")} for _ in ranks]
                if compiled_decode:
                    tasks = [(side, kind, None) for side in ("A", "B") for kind in ("isolated", "graph_whole")]
                else:
                    tasks = [(side, kind, None) for side in ("A", "B") for kind in ("joined", "isolated", "right", "whole")]
                    tasks.extend((side, "left", name) for side in ("A", "B") for name in order[:-1])
                rng.shuffle(tasks)
                for side, kind, left in tasks:
                    if kind in ("isolated", "right"):
                        shuffled = order.copy() if kind == "isolated" else order[1:]
                        rng.shuffle(shuffled)
                        rows = call("isolate", order=shuffled, cycles=spec["isolated_stream_prime_cycles"])
                    elif kind == "graph_whole":
                        rows, _ = forward(prompts, mode="graph_whole")
                    else:
                        rows, _ = forward(prompts, mode=kind, stop_after=left)
                        expected = trace_index.prefix(left)
                    for r, row in enumerate(rows):
                        sample = samples[r][side]
                        if kind in ("right", "isolated"):
                            sample[kind] = row
                            if kind == "isolated":
                                for m, value in row.items():
                                    draws[r][m].append(value)
                        elif kind == "graph_whole":
                            require(row.get("graph_replays") == 1, "compiled decode step did not replay a FULL CUDA graph")
                            sample["whole"] = row["whole"]
                            sample["graph_replays"] = 1
                        else:
                            require(row["order"] == expected and all(captured[r]["records"][m] == rec
                                    for m, rec in row["records"].items()), "unstable native trace")
                            if left:
                                sample["left"][left] = row["elapsed"][left]
                            else:
                                sample[kind] = row[kind]
                for r in ranks:
                    trials[r].append(dict(phase=phase, rep=rep, order=order, **samples[r]))
            for r in ranks:
                records[r][phase] = captured[r]["records"]
                times[r][phase] = {m:dict(mean_ms=mean(values)) for m,values in draws[r].items()}
        inventories = call("inventory", labels=labels)
        extensions = call("extensions")
        if bank_sha256 is not None:
            _verify_loaded_bank_records(bank_sha256, expected_bank_so, extensions)
        if group is not None and group.rank:
            return
        from prismaquant.pact_checkpoint_files import wire_census
        wires = wire_census(checkpoint, modules, manifest, binding)
        rank_files = []
        from prismaquant.activation_operators import candidate_scale_group_k
        from prismaquant.pact_campaign_plan import has_explicit_scale_groups, manifest_role_formats
        fallback = plan.get("scale_group_k", 16)
        mixed_defaults = fallback != 16 and has_explicit_scale_groups(plan)
        for r in ranks:
            operators = {}
            for m,info in dispatched.items():
                roles = info["source_roles"]
                formats, _ = manifest_role_formats(info)
                groups = list(map(candidate_scale_group_k, formats))
                operators[labels[r][m]] = dict(rank=r, modules=[m], structure="routed_moe" if "source_layout" in info else "dense",
                    family=formats[0].split("_R")[0], activation_contract=info["contract"], quantizer=info["contract"],
                    role_order=info["member_order"], role_rows=info["local_role_rows"], columns=info["local_shape"][1],
                    reference_rungs=[p["q256"] for p in roles], alias=m,
                    **(dict(reference_scale_group_k=groups) if any(groups) else {}),
                    **(dict(default_scale_group_k=fallback) if mixed_defaults and formats[0].startswith("TESSERA_E2M1_K2_") else {}),
                    launches={ph:[rr[m]["symbol"],rr[m]["decoder"]] for ph,rr in records[r].items()})
            census = dict(**inventories[r], native_extensions=extensions[r], measurement=measurement, operators=operators, arm=spec["arm"], checkpoint_manifest_sha256=manifest_ref["sha256"],
                isolated_stream_prime_cycles=spec["isolated_stream_prime_cycles"], placement=spec["placement"],
                operative_scales=scales, isolated=times[r], launch_records=records[r], runtime=runtime,
                **wires)
            if plan.get("mixed_specs") or spec.get("mixed_specs"):
                census["price_checks"] = capture_price_checks(contract, census, modules, plan, spec["image"])
            if degree > 1 or "stored_blobs" in binding:
                census["export_binding_sha256"] = spec["export_binding"]["sha256"]
            if degree > 1:
                frames = rank_frames[r]
                census["rank_frames_sha256"] = codec.sha256(frames)
                require(frames.keys() == wires["wire_container_bytes"].keys(), "incomplete producer rank frame roster")
                census["rank_wire_bytes"] = {m:sum(f["bytes"] for f in table.values()) for m,table in frames.items()}
            if ep > 1:
                census["graph_mode"] = graph_mode
            census_ref = write(output,f"census-rank-{r}.json",codec.encoded(census))
            trial_ref = write(output,f"trials-rank-{r}.json",codec.encoded(dict(census_sha256=census_ref["sha256"],measurement=measurement,prime_cycles=spec["isolated_stream_prime_cycles"],rows=trials[r])))
            rank_files.append(dict(census=census_ref, trials=trial_ref))
        if spec["placement"]["layout"] == "uniform":
            write(output, "execution_order.json", codec.encoded(dict(manifest_sha256=manifest_ref["sha256"], ranks=rank_files)))
    except BaseException:
        failed = True
        raise
    finally:
        # After a rank fails, its peers may be waiting in a different collective.
        if group is None or not failed:
            call("close")
        snapshot.require_unchanged()


def route_capture_job(spec, base, output):
    require_spark_host()
    from safetensors.torch import save_file
    from prismaquant.pact_campaign_io import campaign_experts, verify_route_populations
    from prismaquant.pact_campaign_probe import capture_routes, capture_teacher, campaign_capture_guard, read_tensors
    from prismaquant.digests import file_sha256hex

    plan = read_pin(base, spec["plan_inputs"])
    measured_environment(plan, spec, "capture", capture_only=True)
    topo = read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different route topology")
    require(spec["image"].endswith("@"+os.environ["PACT_IMAGE_DIGEST"]), "different route capture image")
    splits = {k: read_tensors(base, spec[k+"_ids"])["input_ids"] for k in ("fit", "gate")}
    inputs = verify_route_populations(spec, base, plan, splits)
    splits = {k: ids.long().cuda() for k, ids in splits.items()}
    path = output / "routing_traces.safetensors"
    with capture_teacher(plan, spec, base, output, campaign_capture_guard("cuda")) as (model, profile, stream):
        modules = {profile.live_to_recipe_name(n): m for n, m in model.named_modules()}
        stacks = {layout["layer"]: modules[name] for name, layout in plan["stacks"].items()}
        require(len(stacks) == len(plan["stacks"]) > 0, "route capture needs one expert stack per routed layer")
        traces = capture_routes(model, stacks, splits, batch=campaign_experts(plan)[1], stream=stream)
    save_file(traces, path)
    write(output, "routes.json", codec.encoded(dict(inputs=inputs, routing_traces={
        "path": path.name, "sha256": file_sha256hex(path), "byte_count": path.stat().st_size})))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["capture-routes", "stage2", "stage4", "replay-prices"])
    stage = parser.parse_args().stage
    if stage == "replay-prices":
        serve_runtime_request(replay_price_census)
        raise SystemExit(0)
    run = route_capture_job if stage == "capture-routes" else partial(measure_arm, stage)
    serve_runtime_request(lambda r: run(r["spec"], Path(r["base"]), Path(r["output"])))
