"""Price one block of the resident teacher against the exact Tessera wire it exports."""
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from .pact_campaign_io import measured_environment, pin, read_pin, require, write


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

    totals, seen = {}, Counter()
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
            seen.update(names)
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
                        gw = g.T @ rows
                        for fmt in formats:
                            rendered = renders[name, fmt]
                            dw = (rendered.float() - w.detach().float()).to(w.dtype).float()
                            qx = _activation_qdq(x, get_format(fmt), maxima, name, fp32=True)
                            ga = g.T @ (qx.reshape_as(rows).float() - rows)
                            z = (gw * dw).sum() + (ga * rendered.float()).sum()
                            key = name, fmt
                            totals[key] = totals.get(key, 0) + z.double().square() / (2 * probes)
    missing = set(renders) - totals.keys()
    require(not missing, f"priced owners received no gradient: {sorted(missing)[:3]}")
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
    config = campaign_json((source / "config.json").read_bytes())
    profile = detect_profile(str(source), config=config)
    source_files = read_pin(base, spec["source_files"])
    from tessera.serving_parts import source_identity
    from tessera.source_digest_cache import SourceDigestCache
    cache_path = Path(spec["source_digest_cache"])
    cache_path.mkdir(exist_ok=True, parents=True)
    source_cache = SourceDigestCache(cache_path, source=source)
    require(source_identity(source, workers=1, digest_cache=source_cache)["files"] == source_files, "teacher checkpoint files differ")
    write(output, "source_digest_receipt.json", codec.encoded(source_cache.receipt()))
    if shared := plan["shared_files"]:
        require(getattr(profile, "trust_remote_code", True) is False and getattr(profile, "file_backed_embedding", None),
                "offloaded teacher requires a native-only profile with file-backed row loading")
        directories = {str(Path(row["source"]).parent) for row in shared["files"].values()}
        directory, = directories
        os.environ["PRISMAQUANT_NGRAM_DIR"] = directory
    target = torch.device(device)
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
    stacks = {b["layer_index"]: modules[b["module"]] for b in topo["blocks"] if b["module"] in plan["stacks"]}
    require(len(stacks) == len(plan["stacks"]) > 0, "route capture needs one expert stack per routed layer")
    splits = {k: read_tensors(base, spec[k+"_ids"])["input_ids"].long().cuda() for k in ("fit", "gate")}
    path = output / "routing_traces.safetensors"
    save_file(capture_routes(model, stacks, splits), path)
    write(output, "routes.json", codec.encoded(dict(inputs=spec, routing_traces={
        "path": path.name, "sha256": file_sha256hex(path), "byte_count": path.stat().st_size})))


def stage1(spec, base, output):
    import torch
    from safetensors import safe_open
    from tessera.export import ActivationSource
    from tessera.export_serving import cached_input_identity, grid_for
    from tessera.cached_unit import make_unit_record
    from tessera.export import encode_linear_planes
    from tessera.wire_recipes import served_recipe
    from tessera.unit_artifact import read_unit_artifact

    from .activation_operators import weight_format

    plan = read_pin(base, spec["plan_inputs"])
    measured_environment(plan, spec, "capture")
    topo = read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different B2 topology")
    from .pact_campaign_plan import producer_blocks
    block, = [b for b in producer_blocks(plan, topo) if b["module"] == spec["block"]]
    formats = [fmt for _, fmt in block["candidate_formats"]]
    members = block["members"][spec["start"]:spec["end"]]
    require(0 <= spec["start"] < spec["end"] <= len(block["members"]), "invalid Stage 1 shard bounds")
    fit = read_tensors(base, spec["fit_ids"])["input_ids"].long().cuda()
    from .activation_operators import grid_activation_contract, requires_input_global_scale
    static = any(requires_input_global_scale(grid_activation_contract(plan["format_entries"][fmt]["grid"],
                 plan["format_entries"][fmt].get("activation_contract"))) for fmt in formats)
    maxima = {}
    if static:
        from .nvfp4_activation_contract import NVFP4_SERVED_ACTIVATION_CONTRACT as contract
        from tessera.fused import shared_input_global_scale
        from tessera.serving.nvfp4_moe_route import _static_input_global
        scales = read_tensors(base, spec["input_scales"])
        grouped = defaultdict(list)
        for name in block["members"]:
            unit = plan["expert_units"].get(name)
            grouped[unit["group"] if unit else block["module"]].append(name)
        for roster in grouped.values():
            raw = torch.stack([scales[n+".input_global_scale"].reshape(()) for n in roster])
            operative = (_static_input_global(raw.cuda(),"cuda").item() if block["module"] in plan["stacks"]
                         else shared_input_global_scale(raw.tolist(),roster))
            for n in roster:
                maxima[n] = contract.input_global_scale_from_max_abs(1.0) / operative
    calibration = read_pin(base, spec["calibration"])
    require(calibration["fit_ids_sha256"] == spec["fit_ids"]["sha256"] and calibration["fit_tokens"] == fit.numel(),
            "Hessian and B2 draws differ")
    model, profile, source_files = native_teacher(plan, spec, base, output)
    modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
    target = fit.device
    desc = plan["expert_units"]
    weights, dense, groups = {}, {}, defaultdict(dict)
    packed = None
    trace = {}
    projections = {}
    for name in members:
        if name in desc:
            unit = desc[name]
            module = modules[block["module"]]
            parent = profile.packed_expert_parent_for_projection(name.rsplit(".", 1)[1])
            roles = profile.packed_expert_projection_names(parent)
            expert = unit["expert"]
            names = tuple(f"{block['module']}.{expert}.{r}" for r in roles)
            require(set(names) <= set(members), "expert shard splits a native projection")
            groups[parent][expert] = names
            weights[name] = getattr(module, parent)[expert].chunk(len(roles), 0)[names.index(name)]
            projections[name] = unit["tensor"]
            packed = module, groups
        else:
            dense[name] = modules[name]
            weights[name] = dense[name].weight
            projections[name] = plan["source_keys"][name]
    trace_ref = spec.get("routing_traces")
    fixed = block["module"] in plan["fixed_members"]
    if packed and not fixed:
        route_path = pin(base, trace_ref).path
        require(file_sha256hex(route_path) == trace_ref["sha256"], "routing trace digest differs")
        prefix = f"fit.layers.{block['layer_index']}."
        with safe_open(route_path, framework="pt", device="cpu") as f:
            trace = {k: f.get_tensor(prefix + k).cuda() for k in ("topk_ids", "topk_weights") if prefix + k in f.keys()}
        require(trace["topk_ids"].shape[:2] == fit.shape, "routing trace shape differs")
    def routes(i):
        return trace["topk_ids"][i], trace["topk_weights"][i] if "topk_weights" in trace else None

    from .tessera_reuse_authority import CANONICAL_CAPTURE
    h_ref = pin(base, spec["hessian_reference"])
    require(h_ref.path.name.endswith(".references.json") and file_sha256hex(h_ref.path) == h_ref.sha256,
            "Stage 1 needs a pinned, bounded fit Hessian reference")
    activation = ActivationSource.from_capture(h_ref.path, canonical_capture=CANONICAL_CAPTURE)
    require(all(activation.provenance[k] == calibration[k] for k in ("text_sha256", "fit_ids_sha256", "fit_tokens")),
            "wire capture and native B2 calibration differ")
    renders, cache, cells = {}, defaultdict(dict), defaultdict(dict)
    for name, w in weights.items():
        tensor = projections[name]
        for fmt in formats:
            wfmt = weight_format(fmt)
            if name not in cache[wfmt]:
                entry = plan["format_entries"][fmt]
                grid, rate = grid_for(entry["grid"]), entry["q256"]
                recipe = served_recipe(grid, rate, "routed_moe" if packed else "dense")
                identity = cached_input_identity(None, w, tensor, desc.get(name), grid, rate, activation=activation)
                extra = activation.for_unit(tensor, w.shape[-1], target, scale_plane=recipe.scale_plane)
                wire = encode_linear_planes(w.float().contiguous(), grid=grid, q256=rate, name=tensor,
                    body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
                    window_seed=recipe.window_seed, window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma,
                    verify=True, **extra)[0].blob
                filename = f"{len(cache[wfmt])}-{wfmt}.tessera"
                ref = write(output, filename, wire)
                record = make_unit_record(wire, identity, filename=filename)
                cache[wfmt][name] = dict(record, rel_path=filename, source_wire_sha256=ref["sha256"])
                renders[name, wfmt] = read_unit_artifact(wire, device=target).to(w.dtype)
            cells[name][fmt] = dict(shape=list(w.shape), wire_sha256=cache[wfmt][name]["source_wire_sha256"])
    cost_ref = {}
    if not fixed:
        result, seen = measure_b2(model, fit, dense, packed, routes,
        {(n,f): renders[n,weight_format(f)] for n in members for f in formats},
        formats, maxima, spec["k_probes"], spec["seed_base"])
        for (name, fmt), value in result.items():
            cells[name][fmt]["b2"] = value
        cost = dict(per_unit=cells, sequences_with_gradient=seen, total_seqs=len(fit), seq_len=fit.shape[1],
            k_probes=spec["k_probes"], seed_base=spec["seed_base"], fit_ids_sha256=spec["fit_ids"]["sha256"],
            weights_sha256=next(iter(source_files.values())) if len(source_files)==1 else codec.sha256(source_files),
            routing_traces_sha256=trace_ref["sha256"] if trace_ref else None, token_scope="all", temperature=1.0,
            probe_distribution="rademacher", components=["W","A","WA"])
        cost_ref["sensitivity"] = write(output,"sensitivity.json",codec.encoded(cost))
    manifest = dict(block=block["module"], start=spec["start"], end=spec["end"], inputs=spec,
        hessian_sha256=h_ref.sha256,
        **cost_ref,
        cache=write(output,"cache.json",codec.encoded(dict(catalog=cache))))
    ref = write(output, "shard.json", codec.encoded(manifest))
    write(output, "shard.pin.json", codec.encoded(ref))
