"""Capture the fit Hessians consumed by the PACT wire and arm exporters."""
from collections import defaultdict
from concurrent.futures import wait
from contextlib import ExitStack
from functools import partial
from importlib.metadata import version
from math import isfinite
import os
from pathlib import Path
from shutil import disk_usage
from unittest.mock import patch

import torch
from safetensors import safe_open
from tessera.checkpoint_identity import SourceSnapshot
from tessera.errors import GrammarError
from tessera.hessian_capture import LOAD_SCHEMA, MAX_METADATA_BYTES
from tessera.tensor_digest import tensor_identity

from . import tessera_calibration_cache as cache
from .activation_cache_io import SerializedEntryDigest, bounded_cpu_float32_isfinite, write_activation_cache_entry
from .digests import DIRECT_ASCII_STRICT as codec, indent2_json_file_bytes
from .dev_mode import CERTIFIED_VALUE, DEV_MODE_ENV
from .file_identity import file_stat_signature
from .exact_activation_contract import activation_cache_filename
from .io_engine import ENGINE
from .layer_streaming import _get_final_norm, _get_layer_list
from .memory_management import reserve_allocation
from .pact_campaign_io import INDEX, campaign_fit_draw, require_hessian_source, require_spark_host, captured_trace, measured_environment, pin, pinned_snapshot, read_pin, require, write
from .pact_campaign_plan import producer_blocks
from .pact_campaign_probe import block_projections, campaign_capture_guard, native_teacher, projection_taps, require_fit_routes
from .source_read_plan import read_artifact_header
from .streaming_initialization import _prefix_layer_index
from .staged_tier_policy import policy_is_active

FINITE_SCRATCH_BYTES = 1 << 20
LAYER_REPLAY_MODELS = frozenset({
    "lfm2", "lfm2_moe", "llama", "qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_moe",
    "qwen3_5_text", "qwen3_5_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text",
})


def _capture_roster(plan, topology, profile, modules):
    header = read_artifact_header(plan["model"])
    layer_prefix = profile.live_to_recipe_name(profile.body_layer_prefix() + ".")
    layers, keys, shapes, filenames = defaultdict(list), {}, {}, set()
    for block in producer_blocks(plan, topology):
        name = block["module"]
        layer = block.get("layer_index", _prefix_layer_index(name, layer_prefix))
        weights, dense, packed = block_projections(plan, block, block["members"], modules, profile)
        for member in block["members"]:
            weight = weights[member]
            unit = plan["expert_units"].get(member)
            tensor = unit["tensor"] if unit else plan["source_keys"][member]
            key = tensor.removesuffix(".weight")
            filename = activation_cache_filename(key)
            shape = [unit["rows"], unit["cols"]] if unit else header[tensor]["shape"]
            require(len(shape) == 2 and list(weight.shape) == shape and min(shape) > 0,
                    f"live weight shape differs for {key}")
            require(member not in keys and key not in shapes and filename not in filenames,
                    f"duplicate capture unit or filename for {key}")
            keys[member], shapes[key] = key, shape
            filenames.add(filename)
        layers[layer if layer is not None else name].append((dense, packed))
    require(keys, "empty Hessian unit roster")
    return layers, keys, shapes


def _fit_route_tensors(plan, spec, base, output, fit, modules):
    if not plan["stacks"]:
        return {}
    ref = captured_trace(plan, spec, base)
    traces = {}
    with pinned_snapshot(pin(base, ref).path, ref["sha256"], "routing trace", output) as path:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name, stack in plan["stacks"].items():
                prefix = f"fit.layers.{stack['layer']}."
                ids, weights = (handle.get_tensor(prefix + key).to(fit.device) for key in ("topk_ids", "topk_weights"))
                require(ids.ndim == 3 and ids.shape == weights.shape and ids.shape[:2] == fit.shape,
                        f"routing trace shape differs for {name}")
                traces[modules[name]] = ids, weights
    return traces


class _FitGram:
    def __init__(self, cols=None):
        self.cols = cols
        self.hessian = self.maximum = None
        self.prefix = []
        self.count = 0

    def accumulate(self, x, max_rows):
        rows = x.reshape(-1, x.shape[-1]).to(torch.float32)
        self.cols = rows.shape[1]
        if not rows.shape[0]:
            return
        gram = rows.t() @ rows
        if self.hessian is None:
            self.hessian = gram
            self.maximum = rows.abs().amax()
        else:
            self.hessian += gram
            self.maximum = torch.maximum(self.maximum, rows.abs().amax())
        room = max_rows - self.count
        if room > 0:
            self.prefix.append(rows[:room].to(device="cpu", copy=True))
        self.count += rows.shape[0]

    def host_tensors(self):
        cols = self.cols
        if self.count == 0:
            return torch.zeros((cols, cols), dtype=torch.float32), torch.empty((0, cols), dtype=torch.float32), 0.0
        return self.hessian.cpu().contiguous(), torch.cat(self.prefix).cpu().contiguous(), float(self.maximum)


class _PackedFitRows:
    """Replay the native Qwen4 expert GEMMs in the exact routed row order."""

    def __init__(self, module, groups, trace_ids):
        self.module, self.groups = module, groups
        self.rows = defaultdict(list)
        self.dispatch = iter(self._dispatch(trace_ids.cpu(), module.num_experts))

    @staticmethod
    def _dispatch(ids, experts):
        for sequence in ids:
            slots = sequence.T.flatten()
            counts = slots.bincount(minlength=experts + 1).tolist()
            order = slots.argsort(stable=True)
            yield counts, order

    def __call__(self, routes, hidden_states, top_k_index, top_k_weights):
        require_fit_routes(top_k_index, top_k_weights, routes)
        experts = self.module
        counts, order = next(self.dispatch)
        order = order.to(hidden_states.device)
        positions, tokens = order.div(hidden_states.shape[0], rounding_mode="floor"), order % hidden_states.shape[0]
        result = torch.zeros_like(hidden_states)
        start = 0
        for expert, count in enumerate(counts[:experts.num_experts]):
            if count == 0:
                continue
            end = start + count
            i, k = tokens[start:end], positions[start:end]
            x = hidden_states[i]
            gate, up = torch.nn.functional.linear(x, experts.gate_up_proj[expert]).chunk(2, dim=-1)
            z = experts.act_fn(gate) * up
            y = torch.nn.functional.linear(z, experts.down_proj[expert]) * top_k_weights[i, k, None]
            result.index_add_(0, i, y.to(result.dtype))
            for parent, rows in (("gate_up_proj", x), ("down_proj", z)):
                if names := self.groups.get(parent, {}).get(expert):
                    self.rows[names].append(rows)
            start = end
        return result

    def grams(self, max_rows):
        buckets = defaultdict(list)
        for names, rows in self.rows.items():
            count = sum(len(x) for x in rows)
            buckets[rows[0].shape[-1], (count - 1).bit_length()].append((names, count, rows))
        self.rows.clear()
        for (cols, power), bucket in buckets.items():
            width = max(1, (128 << 20) // (4 * cols * (cols + 2 * (1 << power))))
            for start in range(0, len(bucket), width):
                batch = bucket[start:start+width]
                selected = [torch.cat(rows) for _, _, rows in batch]
                x = torch.nn.utils.rnn.pad_sequence(selected, batch_first=True).float()
                matrix = torch.bmm(x.transpose(1, 2), x).cpu()
                maxima = x.abs().amax(dim=(1, 2)).tolist()
                for i, ((names, count, _), rows) in enumerate(zip(batch, selected)):
                    gram = _FitGram(cols)
                    gram.hessian, gram.count, gram.maximum = matrix[i].clone(), count, maxima[i]
                    gram.prefix = [rows[:max_rows].to(dtype=torch.float32, device="cpu", copy=True)]
                    yield names, gram


def _row_lookup_workspace_bytes(model, text_config, seq_len):
    from .row_embedding import RowEmbedding

    tables = [module for module in model.modules() if isinstance(module, RowEmbedding)]
    if not tables:
        return 0, 0
    heads = max(1, int(getattr(text_config, "heads_per_ngram", 1) or 1))
    ngram_size = max(1, int(getattr(text_config, "ngram_size", 1) or 1))
    embed_width = max(
        int(getattr(text_config, "ple_embed_dim", 0) or 0),
        int(getattr(text_config, "hidden_size", 0) or 0),
    )
    per_token = ngram_size * heads
    cpu_bytes = device_bytes = 0
    for table in tables:
        src_elem = torch.empty((), dtype=table.source_dtype).element_size()
        dst_elem = table.weight.element_size()
        lookups = (
            max(per_token, (embed_width + table.embedding_dim - 1) // table.embedding_dim)
            if embed_width > 0 else per_token
        )
        ids_count = seq_len * lookups
        unique_rows = min(table.num_embeddings, ids_count)
        unique_index_bytes = unique_rows * 8
        # Host phase 1: ids.detach().cpu() plus torch.unique(sorted=True, return_inverse=True)
        # sort buffers, inverse indices, and unique row IDs.
        sort_peak = 5 * ids_count * 8 + unique_index_bytes
        # Host phase 2: ids/inverse/unique tensors, contiguous source-dtype row buffer,
        # plus unique.tolist() and worst-case scattered read-span tuples in RowEmbedding.forward.
        span_overhead = unique_rows * 256 + len(table.parts) * 256
        read_peak = (
            unique_rows * table.embedding_dim * src_elem
            + 2 * ids_count * 8
            + unique_index_bytes
            + span_overhead
        )
        cpu_bytes += max(sort_peak, read_peak)
        # Device: transferred unique rows, inverse index, and gathered output tensor.
        device_bytes += (unique_rows + ids_count) * table.embedding_dim * dst_elem + ids_count * 8
    return cpu_bytes, device_bytes


def _fit_chunk(model, fit, chunk, traces, max_rows, guard, *, forwards=None):
    dense, packed, grams = {}, {}, defaultdict(_FitGram)
    for layer in chunk:
        for projections, stack in layer:
            dense.update(projections)
            if stack is not None:
                module, groups = stack
                require(module in traces, "packed stack lacks a fit routing trace")
                for parent, experts in groups.items():
                    packed.setdefault(module, {}).setdefault(parent, {}).update(experts)

    widths = {(name,): module.weight.shape[1] for name, module in dense.items()}
    widths.update((siblings, getattr(module, parent).shape[-1]) for module, stack in packed.items()
                  for parent, experts in stack.items() for siblings in experts.values())
    widest = max(widths.values(), default=1)
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    vocab = getattr(text_config, "vocab_size", 0) or getattr(getattr(model, "lm_head", None), "out_features", 0)

    forward_workspace = 4 * fit.shape[1] * (max(int(vocab), widest) if forwards is None else widest)
    hessian_bytes = sum(4 * cols * cols for cols in widths.values())
    prefix_bytes = sum(4 * cols * max_rows for cols in widths.values())
    workspace_bytes = 4 * widest * (2 * widest + fit.shape[1]) + forward_workspace
    row_cpu_bytes, row_device_bytes = _row_lookup_workspace_bytes(model, text_config, fit.shape[1])
    fast = {module: groups for module, groups in packed.items()
            if type(module).__module__.startswith("transformers.models.qwen4_")
            and type(module).__name__ in {"Qwen4MoeTextExperts", "Qwen4ExpTextExperts"}}
    routed_bytes = sum(traces[module][0].numel() * sum(getattr(module, parent).shape[-1]
                       * getattr(module, parent).element_size() for parent in groups)
                       for module, groups in fast.items())
    if fit.is_cuda:
        reserve_allocation(guard.check, "before fit Hessian pass",
                           cpu_bytes=prefix_bytes + row_cpu_bytes + (hessian_bytes + (128 << 20) if fast else 0),
                           device_bytes=hessian_bytes + workspace_bytes + row_device_bytes + routed_bytes
                           + ((256 << 20) if fast else 0))
    else:
        guard.check("before fit Hessian pass",
                    reserve_bytes=hessian_bytes + prefix_bytes + workspace_bytes + row_cpu_bytes + row_device_bytes
                    + routed_bytes + ((256 << 20) if fast else 0))

    def observe(names, x, weights, out):
        require(all(x.shape[-1] == w.shape[1] for w in weights), f"capture input width differs for {names}")
        grams[names].accumulate(x, max_rows)

    def routes(module):
        require(module not in seen, "native forward repeated a routed stack")
        seen.add(module)
        ids, weights = traces[module]
        return ids[sequence], weights[sequence]

    stacks = [(module, packed.get(module), partial(routes, module)) for module in traces]
    direct = {module: _PackedFitRows(module, groups, traces[module][0]) for module, groups in fast.items()}
    if forwards is None:
        forwards = (partial(model, input_ids=ids.unsqueeze(0), use_cache=False) for ids in fit)
    with torch.no_grad(), projection_taps(dense, stacks, observe, capture_packed=direct):
        for sequence, forward in enumerate(forwards):
            seen = set()
            forward()
            require(seen == traces.keys(), "native forward missed a routed stack")
        for capture in direct.values():
            grams.update(capture.grams(max_rows))
    missing = {name for name in dense if (name,) not in grams or not grams[(name,)].count}
    require(not missing, f"no fit rows for {sorted(missing)[:3]}")
    for module, parents in packed.items():
        ids, _ = traces[module]
        for parent, experts in parents.items():
            weight = getattr(module, parent)
            counts = torch.bincount(ids.flatten(), minlength=weight.shape[0]).tolist()
            for expert, names in experts.items():
                gram = grams.setdefault(names, _FitGram(weight.shape[-1]))
                require(gram.count == counts[expert], f"fit row count differs from routes for {names}")
    return grams


def _fit_layers(model, profile, fit, roster, traces, max_rows, guard, width):
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", config)
    head = getattr(model, "lm_head", None)
    if getattr(config, "model_type", None) not in LAYER_REPLAY_MODELS or head is None:
        layers = list(roster.values())
        for start in range(0, len(layers), width):
            yield _fit_chunk(model, fit, layers[start:start+width], traces, max_rows, guard)
        return

    body, layers = _get_layer_list(model)
    ownership = {child: i for i, layer in enumerate(layers) for child in layer.modules()}
    groups = defaultdict(list)
    for blocks in roster.values():
        for dense, packed in blocks:
            owners = {ownership.get(module) for module in dense.values()}
            if packed is not None:
                owners.add(ownership[packed[0]])
            require(len(owners) == 1, "fit capture block crosses decoder layers")
            index, = owners
            require(index is not None or set(dense.values()) == {head},
                    "fit capture projection outside the decoder and head")
            groups[index].append((dense, packed))
    routes = defaultdict(dict)
    for module, trace in traces.items():
        routes[ownership[module]][module] = trace

    hidden = []
    arguments = [[] for _ in layers]
    count, length = fit.shape
    expanded = config.hidden_size * (getattr(config, "hc_count", 1) or 1)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size
    mask_rope = 4 * length * (2 * length + 8 * head_dim)
    reserve_allocation(guard.check, "before fit decoder replay",
                       device_bytes=count * (4 * length * expanded + mask_rope))

    def record(index, hidden_states, *args, **kwargs):
        if index == 0:
            hidden.append(hidden_states)
        arguments[index].append((args, kwargs))
        return hidden_states

    # Keep the native model's exact positions, masks and per-layer arguments.
    with torch.no_grad(), ExitStack() as stack:
        for index, layer in enumerate(layers):
            stack.enter_context(patch.object(layer, "forward", partial(record, index)))
        stack.enter_context(patch.object(head, "forward", lambda x: x))
        for ids in fit:
            model(input_ids=ids.unsqueeze(0), use_cache=False)
    require(len(hidden) == count and all(len(args) == count for args in arguments),
            "native forward did not visit every decoder layer once")

    def advance(layer, sequence, args, kwargs):
        out = layer(hidden[sequence], *args, **kwargs)
        hidden[sequence] = out[0] if isinstance(out, tuple) else out

    for i, layer in enumerate(layers):
        forwards = (partial(advance, layer, sequence, *call) for sequence, call in enumerate(arguments[i]))
        yield _fit_chunk(model, fit, [groups[i]], routes[i], max_rows, guard, forwards=forwards)
        arguments[i].clear()

    if groups[None]:
        norm = _get_final_norm(body)
        def head_input(gram, x):
            x = profile.collapse_hidden_after_layers(x, body)
            gram.accumulate(norm(x) if norm is not None else x, max_rows)
        (name,), = (tuple(dense) for dense, _ in groups[None])
        gram = _FitGram(head.weight.shape[1])
        with torch.no_grad():
            for x in hidden:
                head_input(gram, x)
        require(gram.count == fit.numel(), f"no fit rows for {name}")
        yield {(name,): gram}


def _write_fit_groups(output, groups):
    records = []
    for keys, count, (hessian, inputs, maximum) in reversed(groups):
        require(isfinite(maximum)
                and bounded_cpu_float32_isfinite(hessian, max_scratch_bytes=FINITE_SCRATCH_BYTES)
                and bounded_cpu_float32_isfinite(inputs, max_scratch_bytes=FINITE_SCRATCH_BYTES),
                f"nonfinite fit capture for {keys}")
        identity = tensor_identity(hessian)
        for key in keys:
            digest = SerializedEntryDigest()
            path = write_activation_cache_entry(output / "inputs", key, inputs, source=cache.SOURCE,
                serialized_digest=digest, hessian=hessian, count=count, max_abs=maximum)
            entry = dict(path=str(path.relative_to(output)), sha256=digest.hexdigest())
            records.append((key, entry, count, maximum, identity, digest.bytes))
    return records


def _write_fit_layers(output, layers, keys, guard, lease, *, cuda):
    entries, counts, maxima, identities = {}, {}, {}, {}
    max_file = 0
    pending = []
    workers = max(1, min(4, ENGINE.width - 1))

    def collect():
        nonlocal max_file
        for job in pending:
            for key, entry, count, maximum, identity, size in job.result():
                entries[key], counts[key], maxima[key], identities[key] = entry, count, maximum, identity
                max_file = max(max_file, size)
        pending.clear()

    try:
        for grams in layers:
            lease.require_unchanged()
            collect()
            guard.check("before fit Hessian writes", reserve_bytes=workers * FINITE_SCRATCH_BYTES
                        + sum(4 * (g.cols**2 + g.cols * sum(len(x) for x in g.prefix))
                              for g in grams.values() if g.hessian is None or g.hessian.is_cuda))
            groups = [(tuple(keys[name] for name in names), gram.count, gram.host_tensors())
                      for names, gram in grams.items()]
            grams.clear()
            pending.extend(ENGINE.submit(_write_fit_groups, output, groups[i::workers])
                           for i in range(min(workers, len(groups))))
            del groups
            if cuda:
                torch.cuda.empty_cache()
            guard.check("after fit Hessian pass")
        collect()
    finally:
        wait(pending)
        layers.close()
    return entries, counts, maxima, identities, max_file


def _sync_capture(output):
    import ctypes

    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if ctypes.CDLL(None, use_errno=True).syncfs(fd):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), output)
    finally:
        os.close(fd)


def _publish_fit_reference(output, final_output, *, spec, calibration, counts, identities, census, manifest, max_file):
    output = output.resolve()
    meta = {name: torch.empty(item["shape"], dtype=torch.float32, device="meta") for name, item in identities.items()}
    policy = dict(schema=LOAD_SCHEMA, max_metadata_bytes=MAX_METADATA_BYTES, max_file_bytes=max_file,
                  max_hessian_bytes=max(h.nbytes for h in meta.values()))
    descriptor = cache.canonical_hessian_reference_descriptor(
        hessians=meta, counts=counts, identities=identities, provenance=dict(calibration, hessian_role="fit"),
        canonical_capture=dict(path=output / manifest["path"], sha256=manifest["sha256"]),
        census_path=output / census["path"], load_policy=policy)
    published_paths = {key: dict(descriptor[key], path=str(final_output / record["path"]))
                       for key, record in (("canonical_capture", manifest), ("census", census))}
    bound = max(census["byte_count"], manifest["byte_count"],
                *(len(indent2_json_file_bytes(doc)) for doc in (descriptor, descriptor | published_paths)))
    require(bound <= MAX_METADATA_BYTES, "fit reference metadata exceeds Tessera's size limit")
    descriptor["load_policy"]["max_metadata_bytes"] = bound
    validation = output / "staged.references.json"
    try:
        cache.write_hessian_reference(validation, descriptor)
    except GrammarError as error:
        raise ValueError(f"Tessera refused the fit Hessian reference: {error}") from error
    validation.unlink()
    ref = write(output, "hessian_capture.references.json", indent2_json_file_bytes(descriptor | published_paths))
    write(output, "hessians.json", codec.encoded(dict(inputs=spec, capture_manifest=manifest, census=census,
                                                      hessian_reference=ref)))
    write(output, "hessian_capture.pin.json", codec.encoded(ref))


def capture_hessians(spec, base, output, *, final_output, device="cuda"):
    require_spark_host()
    require(not policy_is_active(), "resident Hessian capture requires direct authenticated shard reads")
    plan = read_pin(base, spec["plan_inputs"])
    topology = read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different Hessian topology")
    measured_environment(plan, spec, "capture", capture_only=True)
    width, max_rows = spec.get("layers_per_pass", 2), spec.get("max_act_rows", 1)
    require(all(type(v) is int and v > 0 for v in (width, max_rows)), "invalid layers_per_pass or max_act_rows")
    fit, calibration = campaign_fit_draw(plan, spec, base)
    fit = fit.to(device=device, dtype=torch.long)
    guard = campaign_capture_guard(fit.device)
    source = Path(plan["model"])
    lease = SourceSnapshot(source, lambda path: file_stat_signature(path.stat()))
    for path in cache.capture_source_files(source):
        lease.watch(path)
    for row in plan["shared_files"].get("files", {}).values():
        path = Path(row["source"])
        for item in (path, path.parent / "row-binding.json", path.parent / "ngram.index.json"):
            lease.watch(item)
    expected = read_pin(base, spec["source_files"])
    producer = dict(files=expected, config_sha256=plan["config_sha256"],
                    auxiliary_sha256={INDEX: plan["index_sha256"]} if plan["index_sha256"] is not None else {})
    with (patch.dict(os.environ, {DEV_MODE_ENV: CERTIFIED_VALUE}),
          cache.CaptureSourceAuthentication.recording(source, producer, resource_check=guard.check,
                                                      release_read_pages=True) as owner):
        model, profile, _ = native_teacher(plan, spec, base, output, device=device, source_authentication=owner,
            resource_check=guard.check, prefetch_headroom=(
                lambda: min(guard.headroom_bytes(), guard.device_headroom_bytes())) if fit.is_cuda else None)
        if fit.is_cuda and ENGINE.width > 1:
            from .row_embedding import RowEmbedding
            for table in model.modules():
                if isinstance(table, RowEmbedding):
                    table.forward = partial(table.forward, submit_read=ENGINE.submit)
        receipt = owner.authenticate_complete_source()
        source_files = {row["name"]: row["sha256"] for row in receipt["verified_files"]}
        require_hessian_source(plan, expected, source_files)
        modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
        layers, keys, shapes = _capture_roster(plan, topology, profile, modules)
        sizes = [4 * cols * (cols + max_rows) + 16384 for _, cols in shapes.values()]
        required = sum(sizes) + max(sizes) + (64 << 20)
        require(disk_usage(output).free >= required, f"insufficient disk space for fit Hessians: need {required} bytes")
        traces = _fit_route_tensors(plan, spec, base, output, fit, modules)
        passes = _fit_layers(model, profile, fit, layers, traces, max_rows, guard, width)
        entries, counts, maxima, identities, max_file = _write_fit_layers(
            output, passes, keys, guard, lease, cuda=fit.is_cuda)
        lease.require_unchanged()
    runtime = dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=version("transformers"))
    fields = dict(model_load_contract=model._prismaquant_resident_source_initialization,
                  capture_runtime=runtime, attention_implementation="eager")
    census = write(output, "census.json", codec.encoded(dict(model=plan["model"], unit_shapes=shapes,
                    counts=counts, max_abs=maxima, **fields)))
    identity = cache.bind_capture_source(dict(schema=cache.SCHEMA, census_sha256=census["sha256"],
        calibration=calibration, max_act_rows=max_rows, storage_source=cache.SOURCE, units=shapes, **fields), source_files)
    manifest = cache.validate_capture_contract(dict(schema=cache.SCHEMA, status="complete", identity=identity, entries=entries))
    record = write(output, "capture_manifest.json", codec.encoded(manifest))
    _publish_fit_reference(output, final_output, spec=spec, calibration=calibration, counts=counts, identities=identities,
                           census=census, manifest=record, max_file=max_file)
    _sync_capture(output)
