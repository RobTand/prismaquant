"""Price one block of the resident teacher against the exact Tessera wire it exports."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from .pact_campaign_io import measured_environment, pin, pinned_snapshot, read_pin, require, write


@contextmanager
def projection_taps(dense, packed, observe, routes):
    """Observe native Linear outputs and the F.linear calls on packed expert views."""
    import torch
    from torch.nn import functional as F

    from .sensitivity_probe import _packed_expert_slice_index

    def hook(name, module, args, out):
        observe((name,), args[0], (module.weight,), out)

    with ExitStack() as taps:
        for name, module in dense.items():
            taps.enter_context(module.register_forward_hook(partial(hook, name)))
        if packed:
            module, groups = packed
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
                with patch.object(F, "linear", tapped):
                    return original(hidden_states, top_k_index, top_k_weights)

            taps.enter_context(patch.object(module, "forward", forward))
        yield


def measure_b2(model, fit_ids, dense, packed, routes, renders, formats, maxima, probes, seed):
    """Accumulate half the squared joint W+A+WA projection per sequence and probe."""
    import torch
    from .format_registry import get_format
    from .kl_fisher import fisher_probe_scalar
    from .perturbed_x_cache import _activation_qdq

    from .activation_operators import candidate_activation, requires_input_global_scale, resolve_activation_contract, weight_format
    candidates = [(fmt, get_format(fmt), maxima if requires_input_global_scale(resolve_activation_contract(
        weight_format(fmt).rsplit("_R", 1)[0], candidate_activation(fmt))) else {}) for fmt in formats]
    totals, seen = {}, {}
    captured = []
    require(probes > 0 and fit_ids.ndim == 2 and fit_ids.numel() > 0, "empty B2 calibration")

    def observe(names, x, weights, out):
        # A frozen projection of rows fetched with integer IDs has no upstream grad_fn.
        captured.append((out.requires_grad_(True), names, x.detach(), weights))

    with projection_taps(dense, packed, observe, lambda: routes(sequence)):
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


def read_tensors(base, ref):
    from safetensors.torch import load

    raw = pin(base, ref).path.read_bytes()
    require(bytes_sha256hex(raw) == ref["sha256"], "calibration tensor SHA-256 differs")
    return load(raw)


def native_teacher(plan, spec, base, output, *, device="cuda"):
    import os
    import torch
    from .memory_management import CaptureMemoryGuard
    from .model_profiles import detect_profile
    from .streaming_model import load_resident_source_model
    from .pact_campaign_io import campaign_json

    source = Path(plan["model"])
    from .pact_campaign_io import loader_inventory, readonly_files
    from .pact_campaign_offload import bind_shared_view
    loader_inventory(source, readonly=True)
    config = campaign_json((source / "config.json").read_bytes())
    profile = detect_profile(str(source), config=config)
    from .pact_campaign_wire import campaign_source
    source_files = campaign_source(plan, spec, base, output)["files"]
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
            offload_folder=str(output / "source"), resource_check=CaptureMemoryGuard(target).check,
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


def route_capture_job(spec, base, output):
    from safetensors.torch import save_file

    plan = read_pin(base, spec["plan_inputs"])
    measured_environment(plan, spec, "capture")
    topo = read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different route topology")
    model, profile, _ = native_teacher(plan, spec, base, output)
    modules = {profile.live_to_recipe_name(n): m for n, m in model.named_modules()}
    stacks = {layout["layer"]: modules[name] for name, layout in plan["stacks"].items()}
    require(len(stacks) == len(plan["stacks"]) > 0, "route capture needs one expert stack per routed layer")
    splits = {k: read_tensors(base, spec[k+"_ids"])["input_ids"].long().cuda() for k in ("fit", "gate")}
    path = output / "routing_traces.safetensors"
    save_file(capture_routes(model, stacks, splits), path)
    write(output, "routes.json", codec.encoded(dict(inputs=spec, routing_traces={
        "path": path.name, "sha256": file_sha256hex(path), "byte_count": path.stat().st_size})))


def source_activation_scales(plan, block, scales, device):
    import torch
    from tessera.fused import shared_input_global_scale
    from tessera.serving_parts import source_input_scale_key
    from tessera.serving.nvfp4_moe_route import _static_input_global

    groups = defaultdict(dict)
    for name in block["members"]:
        unit = plan["expert_units"].get(name)
        tensor = unit["tensor"] if unit else plan["source_keys"][name]
        groups[unit["group"] if unit else block["module"]][name] = source_input_scale_key(tensor)
    result = {}
    for members in groups.values():
        keys = list(dict.fromkeys(members.values()))
        raw = torch.stack([scales[k].reshape(()) for k in keys]).float()
        require(bool((torch.isfinite(raw) & (raw > 0)).all()), "invalid source activation scale")
        scale = (_static_input_global(raw.to(device), device).item() if block["module"] in plan["stacks"]
                 else shared_input_global_scale(raw.tolist(), keys))
        result.update(dict.fromkeys(members, scale))
    return result


def stage1(spec, base, output):
    import torch
    from safetensors import safe_open
    from .pact_campaign_wire import scored_wires, shard_roster

    plan = read_pin(base, spec["plan_inputs"])
    measured_environment(plan, spec, "capture")
    block, members, formats = shard_roster(plan, read_pin(base, spec["topology"]), spec)
    fit = read_tensors(base, spec["fit_ids"])["input_ids"].long().cuda()
    from .activation_operators import grid_activation_contract, requires_input_global_scale
    static = {fmt for fmt in formats if requires_input_global_scale(grid_activation_contract(
        plan["format_entries"][fmt]["grid"], plan["format_entries"][fmt].get("activation_contract")))}
    input_globals = {}
    maxima = {}
    if static:
        from .nvfp4_activation_contract import NVFP4_SERVED_ACTIVATION_CONTRACT as contract
        input_globals = source_activation_scales(plan, block, read_tensors(base, spec["input_scales"]), "cuda")
        maxima = {n: contract.input_global_scale_from_max_abs(1.0) / scale for n, scale in input_globals.items()}
    calibration = read_pin(base, spec["calibration"])
    from .tensor_digests import token_ids_int32_sha256
    require(calibration["fit_ids_sha256"] == token_ids_int32_sha256(fit) and calibration["fit_tokens"] == fit.numel(),
            "Hessian and B2 draws differ")
    model, profile, source_files = native_teacher(plan, spec, base, output)
    modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
    desc = plan["expert_units"]
    weights, dense, groups = {}, {}, defaultdict(dict)
    packed = None
    trace = {}
    member_set = set(members)
    for name in members:
        if name in desc:
            unit = desc[name]
            module = modules[block["module"]]
            parent = profile.packed_expert_parent_for_projection(name.rsplit(".", 1)[1])
            roles = profile.packed_expert_projection_names(parent)
            expert = unit["expert"]
            names = tuple(f"{block['module']}.{expert}.{r}" for r in roles)
            require(set(names) <= member_set, "expert shard splits a native projection")
            groups[parent][expert] = names
            weights[name] = getattr(module, parent)[expert].chunk(len(roles), 0)[names.index(name)]
            packed = module, groups
        else:
            dense[name] = modules[name]
            weights[name] = dense[name].weight
    trace_ref = spec.get("routing_traces")
    fixed = block["module"] in plan["fixed_members"]
    if packed and not fixed:
        route_path = pin(base, trace_ref).path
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
        cost = dict(plan_inputs_sha256=spec["plan_inputs"]["sha256"], per_unit=cells, sequences_with_gradient=seen, total_seqs=len(fit), seq_len=fit.shape[1],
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
