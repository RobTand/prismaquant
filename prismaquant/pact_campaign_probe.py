"""Price one block of the resident teacher against the exact Tessera wire it exports."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_io import read_tensors, measured_environment, pin, pinned_snapshot, read_pin, require, write, require_spark_host


def block_projections(plan, block, members, modules, profile):
    """Resolve producer members to their native Linear or packed parameter views."""
    weights, dense, groups = {}, {}, defaultdict(dict)
    member_set = set(members)
    packed = None
    for name in members:
        if name in plan["expert_units"]:
            unit = plan["expert_units"][name]
            module = modules[block["module"]]
            parent = profile.packed_expert_parent_for_projection(name.rsplit(".", 1)[1])
            roles = profile.packed_expert_projection_names(parent)
            expert = unit["expert"]
            names = tuple(f"{block['module']}.{expert}.{role}" for role in roles)
            require(set(names) <= member_set, "expert shard splits a native projection")
            groups[parent][expert] = names
            weights[name] = getattr(module, parent)[expert].chunk(len(roles), 0)[names.index(name)]
            packed = module, groups
        else:
            dense[name] = modules[name]
            weights[name] = dense[name].weight
    return weights, dense, packed


def _packed_forward_tap(module, groups, observe, routes):
    import torch
    from torch.nn import functional as F
    from .sensitivity_probe import _packed_expert_slice_index

    original, linear = module.forward, F.linear

    def tapped(x, weight, bias=None):
        out = linear(x, weight, bias)
        for parameter, units in groups.items():
            expert = _packed_expert_slice_index(weight, getattr(module, parameter))
            if expert in units:
                names = units[expert]
                observe(names, x, weight.chunk(len(names), dim=0), out)
                break
        return out

    def forward(hidden_states, top_k_index, top_k_weights):
        expected_ids, expected_weights = routes()
        require(torch.equal(top_k_index, expected_ids), "native expert routes differ from calibration")
        if expected_weights is not None:
            require(torch.equal(top_k_weights, expected_weights), "native routing weights differ from calibration")
        if groups:
            with patch.object(F, "linear", tapped):
                return original(hidden_states, top_k_index, top_k_weights)
        return original(hidden_states, top_k_index, top_k_weights)

    return patch.object(module, "forward", forward)


@contextmanager
def projection_taps(dense, packed, observe):
    """Observe Linear outputs and check routing on each native packed stack."""
    def hook(name, module, args, out):
        observe((name,), args[0], (module.weight,), out)

    with ExitStack() as taps:
        for name, module in dense.items():
            taps.enter_context(module.register_forward_hook(partial(hook, name)))
        for module, groups, routes in packed:
            taps.enter_context(_packed_forward_tap(module, groups, observe, routes))
        yield


def measure_b2(model, fit_ids, dense, packed, routes, renders, formats, maxima, probes, seed):
    """Accumulate half the squared joint W+A+WA projection per sequence and probe."""
    import torch
    from .format_registry import get_format
    from .kl_fisher import fisher_probe_scalar
    from .perturbed_x_cache import _activation_qdq

    specs = {fmt: get_format(fmt) for fmt in formats}
    candidates = [(fmt, spec, maxima if spec.static_activation_contract else {}) for fmt, spec in specs.items()]
    totals, seen = {}, {}
    captured = []
    require(probes > 0 and fit_ids.ndim == 2 and fit_ids.numel() > 0, "empty B2 calibration")

    def observe(names, x, weights, out):
        # A frozen projection of rows fetched with integer IDs has no upstream grad_fn.
        captured.append((out.requires_grad_(True), names, x.detach(), weights))

    stacks = [(*packed, lambda: routes(sequence))] if packed else []
    with projection_taps(dense, stacks, observe):
        for sequence, ids in enumerate(fit_ids):
            captured.clear()
            logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits
            names = [name for _, group, _, _ in captured for name in group]
            require(len(names) == len(set(names)) and dense.keys() <= set(names), "incomplete or repeated dense taps")
            if not captured:
                continue  # This token window did not route to this expert shard.
            active = {}
            for probe in range(probes):
                scalar = fisher_probe_scalar(logits, seed=seed + probe, token_scope="all", distribution="rademacher",
                                             global_row_offset=sequence, token_count_override=fit_ids.numel())
                require(scalar.requires_grad, f"priced owners have no gradient: {names[:3]}")
                grads = torch.autograd.grad(scalar, [out for out, *_ in captured], retain_graph=probe + 1 < probes,
                                            allow_unused=True)
                for (_, group, x, weights), grad in zip(captured, grads, strict=True):
                    require(grad is not None, f"priced projection has no gradient: {group}")
                    rows = x.reshape(-1, x.shape[-1]).float()
                    for name, w, g in zip(group, weights, grad.split([w.shape[0] for w in weights], -1), strict=True):
                        g = g.detach().reshape(-1, w.shape[0]).float()
                        active[name] = g.any() | active.get(name, False)
                        gw = g.T @ rows
                        for fmt, format_spec, activation_maxima in candidates:
                            rendered = renders[name, fmt]
                            dw = (rendered.float() - w.detach().float()).to(w.dtype).float()
                            qx = _activation_qdq(x, format_spec, activation_maxima, name, fp32=True)
                            ga = g.T @ (qx.reshape_as(rows).float() - rows)
                            z = (gw * dw).sum() + (ga * rendered.float()).sum()
                            key = name, fmt
                            totals[key] = totals.get(key, 0) + z.double().square() / (2 * probes)
            for name, present in active.items():
                seen[name] = seen.get(name, 0) + present.long()
    seen = {name:count.item() for name,count in seen.items()}
    missing = set(renders) - totals.keys()
    require(not missing, f"priced owners received no gradient: {sorted(missing)[:3]}")
    inactive = [n for n, count in seen.items() if not count]
    require(not inactive, f"priced owners have no nonzero cotangent: {inactive[:3]}")
    result = {key: value.item() for key, value in totals.items()}
    from math import isfinite
    require(all(isfinite(v) for v in result.values()), "nonfinite B2")
    return result, dict(seen)


def campaign_capture_guard(device):
    """Split CPU cgroup and CUDA device envelopes for Spark capture stages."""
    import math
    import torch
    from .memory_management import (
        CaptureMemoryGuard,
        DEFAULT_HOST_FLOOR_BYTES,
        allocator_device,
        enforce_device_envelope,
    )

    target = torch.device(device)
    if target.type != "cuda":
        return CaptureMemoryGuard(target)
    total = int(torch.cuda.get_device_properties(target).total_memory)
    reserve = max(DEFAULT_HOST_FLOOR_BYTES + CaptureMemoryGuard.MARGIN_BYTES, total // 8)
    device_bytes = total - reserve
    require(device_bytes > 0, "CUDA device memory too small for capture guard reserve")
    tighter_existing = False
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if callable(get_fraction):
        existing = float(get_fraction(allocator_device(target)))
        if math.isfinite(existing) and 0.0 <= existing < 1.0:
            existing_bytes = math.floor(existing * total)
            require(existing_bytes > 0, "existing CUDA allocator envelope is too small for capture")
            if existing_bytes <= device_bytes:
                device_bytes = existing_bytes
                tighter_existing = True
    guard = CaptureMemoryGuard(target, device_bytes=device_bytes)
    if not tighter_existing:
        enforce_device_envelope(target, device_bytes, where="PACT campaign capture")
    return guard


def native_teacher(plan, spec, base, output, *, device="cuda", source_authentication=None, resource_check=None):
    require_spark_host()
    import os
    import torch
    from .model_profiles import detect_profile
    from .streaming_model import load_resident_source_model
    from .pact_campaign_io import campaign_json

    source = Path(plan["model"])
    from .pact_campaign_io import loader_inventory, readonly_files
    from .pact_campaign_offload import bind_shared_view
    loader_inventory(source, readonly=True)
    config_path = source / "config.json"
    config = (source_authentication.read_json(config_path) if source_authentication is not None
              else campaign_json(config_path.read_bytes()))
    profile = detect_profile(str(source), config=config)
    from .pact_campaign_wire import campaign_source
    source_files = (read_pin(base, spec["source_files"]) if source_authentication is not None
                    else campaign_source(plan, spec, base, output)["files"])
    if shared := plan["shared_files"]:
        require(getattr(profile, "trust_remote_code", True) is False and getattr(profile, "file_backed_embedding", None),
                "offloaded teacher requires a native-only profile with file-backed row loading")
        directories = {str(Path(row["source"]).parent) for row in shared["files"].values()}
        directory, = directories
        from .ngram_source import open_replica
        replica = Path(directory)
        readonly_files([replica/"ngram.index.json", replica/"row-binding.json"])
        mapping, binding = open_replica(source, replica)
        require(binding == shared["row_binding"] and mapping == shared["weight_map"],
                "native replica differs from authenticated index or binding")
        bind_shared_view(shared, replica, mapping)

    target = torch.device(device)
    with patch.dict(os.environ):
        os.environ.pop("PRISMAQUANT_NGRAM_DIR", None)
        if shared:
            os.environ["PRISMAQUANT_NGRAM_DIR"] = directory
        model = load_resident_source_model(str(source), device=target, dtype=torch.bfloat16,
            offload_folder=str(output / "source"), resource_check=resource_check or campaign_capture_guard(target).check,
            source_authentication=source_authentication,
            replica_binding=shared["row_binding"] if shared and source_authentication is not None else None,
            attn_implementation="eager").eval().requires_grad_(False)
    if shared:
        from .row_embedding import RowEmbedding
        table, = [m for name,m in model.named_modules() if name.endswith(profile.file_backed_embedding)]
        require(isinstance(table, RowEmbedding) and table.weight.untyped_storage().nbytes() == 0
                and model._prismaquant_ngram_source["content_sha256"] == shared["row_binding"]["content_sha256"],
                "native teacher did not load the pinned file-backed table")
    return model, profile, source_files


def capture_routes(model, stacks, splits):
    """Capture the indices and weights received by the native eager experts."""
    import torch
    packed = {}
    with ExitStack() as handles, torch.no_grad():
        received = {}
        def tap(layer, _module, args):
            _, ids, weights = args
            require(layer not in received and ids.shape == weights.shape, "duplicate or incomplete expert draw")
            received[layer] = (ids.detach().cpu(), weights.detach().cpu())
        for layer, module in stacks.items():
            handles.enter_context(module.register_forward_pre_hook(partial(tap, layer)))
        for split, windows in splits.items():
            draws = defaultdict(list)
            for tokens in windows:
                received.clear()
                model(input_ids=tokens.unsqueeze(0), use_cache=False)
                require(received.keys() == stacks.keys(), "native forward missed a routed stack")
                for layer, (ids, weights) in received.items():
                    require(ids.ndim == 2 and ids.shape[0] == tokens.numel(), "invalid native route shape")
                    for key, value in (("topk_ids", ids), ("topk_weights", weights)):
                        draws[f"{split}.layers.{layer}.{key}"].append(value)
            packed.update({key: torch.stack(rows) for key, rows in draws.items()})
    return packed


def source_activation_scales(plan, block, scales, device, *, campaign):
    import torch
    from tessera.fused import shared_input_global_scale
    from tessera.serving_parts import source_input_scale_key
    from .pact_campaign_io import runtime_command

    groups = defaultdict(dict)
    for name in block["members"]:
        unit = plan["expert_units"].get(name)
        tensor = unit["tensor"] if unit else plan["source_keys"][name]
        groups[unit["group"] if unit else block["module"]][name] = source_input_scale_key(tensor)
    scales_by_group = {}
    for group, members in groups.items():
        keys = list(dict.fromkeys(members.values()))
        raw = torch.stack([scales[k].reshape(()) for k in keys]).float()
        require(bool((torch.isfinite(raw) & (raw > 0)).all()), "invalid source activation scale")
        scales_by_group[group] = raw.tolist()
        if block["module"] not in plan["stacks"]:
            return dict.fromkeys(members, shared_input_global_scale(raw.tolist(), keys))
    receipt = runtime_command(["-m", "tools.pact_runtime_scales"],
                              dict(groups=scales_by_group, device=str(device), block=block, plan_sha256=codec.sha256(plan),
                                   campaign=campaign))
    require(receipt.keys() == groups.keys(), "incomplete routed scale receipt")
    return {member: receipt[group] for group, members in groups.items() for member in members}


def stage1(spec, base, output):
    require_spark_host()
    import torch
    from safetensors import safe_open
    from .pact_campaign_wire import scored_wires, shard_roster

    plan = read_pin(base, spec["plan_inputs"])
    measured_environment(plan, spec, "capture")
    block, members, formats = shard_roster(plan, read_pin(base, spec["topology"]), spec)
    from .joint_served_activation import bind_joint_served_quantizer, static_activation_contract_for
    fixed = block["module"] in plan["fixed_members"]
    static = {fmt for fmt in formats if not fixed and static_activation_contract_for(fmt)}
    quantizer = bind_joint_served_quantizer({block["module"]: static}, context="PACT Stage 1 B2")
    fit = read_tensors(base, spec["fit_ids"])["input_ids"].long().cuda()
    input_globals = {}
    maxima = {}
    if static:
        from .nvfp4_activation_contract import NVFP4_SERVED_ACTIVATION_CONTRACT as contract
        input_globals = source_activation_scales(plan, block, read_tensors(base, spec["input_scales"]), "cuda", campaign=spec)
        maxima = {n: contract.input_global_scale_from_max_abs(1.0) / scale for n, scale in input_globals.items()}
    calibration = read_pin(base, spec["calibration"])
    from .tensor_digests import token_ids_int32_sha256
    require(calibration["fit_ids_sha256"] == token_ids_int32_sha256(fit) and calibration["fit_tokens"] == fit.numel(),
            "Hessian and B2 draws differ")
    model, profile, source_files = native_teacher(plan, spec, base, output)
    modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
    weights, dense, packed = block_projections(plan, block, members, modules, profile)
    trace = {}
    trace_ref = spec.get("routing_traces")
    if packed and not fixed:
        from .pact_campaign_io import captured_trace
        route_path = pin(base, captured_trace(plan, spec, base)).path
        prefix = f"fit.layers.{block['layer_index']}."
        with pinned_snapshot(route_path, trace_ref["sha256"], "routing trace", output) as path, safe_open(path, framework="pt", device="cpu") as f:
            trace = {k: f.get_tensor(prefix + k).cuda() for k in ("topk_ids", "topk_weights") if prefix + k in f.keys()}
        require(trace["topk_ids"].shape[:2] == fit.shape, "routing trace shape differs")
    def routes(i):
        return trace["topk_ids"][i], trace["topk_weights"][i] if "topk_weights" in trace else None

    renders, cells, cache = scored_wires(weights, formats, spec, base)
    cost_ref = {}
    if not fixed:
        result, seen = measure_b2(model, fit, dense, packed, routes,
            renders,
            formats, maxima, spec["k_probes"], spec["seed_base"])
        for (name, fmt), value in result.items():
            cells[name][fmt]["b2"] = value
            if fmt in static:
                cells[name][fmt].update(input_scales_sha256=spec["input_scales"]["sha256"],
                                        input_global_scale=input_globals[name])
        cost = dict(served_quantizer=quantizer, plan_inputs_sha256=spec["plan_inputs"]["sha256"], per_unit=cells, sequences_with_gradient=seen, total_seqs=len(fit), seq_len=fit.shape[1],
            k_probes=spec["k_probes"], seed_base=spec["seed_base"], fit_ids_sha256=spec["fit_ids"]["sha256"],
            weights_sha256=next(iter(source_files.values())) if len(source_files)==1 else codec.sha256(source_files),
            routing_traces_sha256=trace_ref["sha256"] if trace_ref else None, token_scope="all", temperature=1.0,
            probe_distribution="rademacher", components=["W","A","WA"],
            weight_delta_contract="source_dtype_render_and_delta_with_fp32_accumulation")
        cost_ref["sensitivity"] = write(output,"sensitivity.json",codec.encoded(cost))
    manifest = dict(block=block["module"], start=spec["start"], end=spec["end"], inputs=spec,
        hessian_sha256=spec["hessian_reference"]["sha256"],
        **cost_ref,
        cache=write(output,"cache.json",codec.encoded(dict(catalog=cache))))
    ref = write(output, "shard.json", codec.encoded(manifest))
    write(output, "shard.pin.json", codec.encoded(ref))
