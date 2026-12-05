"""Capture the fit Hessians consumed by the PACT wire and arm exporters."""
from collections import defaultdict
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
from tessera.hessian_capture import LOAD_SCHEMA, MAX_METADATA_BYTES
from tessera.tensor_digest import tensor_identity

from . import tessera_calibration_cache as cache
from .activation_cache_io import (
    SerializedEntryDigest, bounded_cpu_float32_isfinite, release_activation_cache_file_pages,
    write_activation_cache_entry,
)
from .digests import DIRECT_ASCII_STRICT as codec, indent2_json_file_bytes
from .dev_mode import CERTIFIED_VALUE, DEV_MODE_ENV
from .file_identity import file_stat_signature
from .exact_activation_contract import activation_cache_filename
from .pact_campaign_io import INDEX, campaign_fit_draw, require_hessian_source, require_spark_host, captured_trace, measured_environment, pin, pinned_snapshot, read_pin, require, write
from .pact_campaign_plan import producer_blocks
from .pact_campaign_probe import block_projections, campaign_capture_guard, native_teacher, projection_taps
from .source_read_plan import read_artifact_header
from .streaming_initialization import _prefix_layer_index
from .staged_tier_policy import policy_is_active

FINITE_SCRATCH_BYTES = 1 << 20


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
    return list(layers.values()), keys, shapes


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
    def __init__(self):
        self.hessian = self.maximum = None
        self.prefix = []
        self.count = 0

    def accumulate(self, x, max_rows):
        rows = x.reshape(-1, x.shape[-1]).to(torch.float32)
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


def _fit_chunk(model, fit, chunk, traces, max_rows, guard):
    dense, packed, grams = {}, {}, defaultdict(_FitGram)
    for layer in chunk:
        for projections, stack in layer:
            dense.update(projections)
            if stack is not None:
                module, groups = stack
                require(module in traces, "packed stack lacks a fit routing trace")
                packed[module] = groups

    widths = {(name,): module.weight.shape[1] for name, module in dense.items()}
    widths.update((siblings, getattr(module, parent).shape[-1]) for module, stack in packed.items()
                  for parent, experts in stack.items() for siblings in experts.values())
    widest = max(widths.values())
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    vocab = getattr(text_config, "vocab_size", 0) or getattr(getattr(model, "lm_head", None), "out_features", 0)
    from .memory_management import reserve_allocation

    forward_workspace = 4 * fit.shape[1] * max(int(vocab), widest)
    hessian_bytes = sum(4 * cols * cols for cols in widths.values())
    prefix_bytes = sum(4 * cols * max_rows for cols in widths.values())
    workspace_bytes = 4 * widest * (2 * widest + fit.shape[1]) + forward_workspace
    row_cpu_bytes, row_device_bytes = _row_lookup_workspace_bytes(model, text_config, fit.shape[1])
    if fit.is_cuda:
        reserve_allocation(guard.check, "before fit Hessian pass",
                           cpu_bytes=prefix_bytes + row_cpu_bytes,
                           device_bytes=hessian_bytes + workspace_bytes + row_device_bytes)
    else:
        guard.check("before fit Hessian pass",
                    reserve_bytes=hessian_bytes + prefix_bytes + workspace_bytes + row_cpu_bytes + row_device_bytes)

    def observe(names, x, weights, out):
        require(all(x.shape[-1] == w.shape[1] for w in weights), f"capture input width differs for {names}")
        grams[names].accumulate(x, max_rows)

    def routes(module):
        require(module not in seen, "native forward repeated a routed stack")
        seen.add(module)
        ids, weights = traces[module]
        return ids[sequence], weights[sequence]

    stacks = [(module, packed.get(module), partial(routes, module)) for module in traces]
    with torch.no_grad(), projection_taps(dense, stacks, observe):
        for sequence, ids in enumerate(fit):
            seen = set()
            model(input_ids=ids.unsqueeze(0), use_cache=False)
            require(seen == traces.keys(), "native forward missed a routed stack")
    missing = {name for group in widths if group not in grams or not grams[group].count for name in group}
    require(not missing, f"no fit rows for {sorted(missing)[:3]}")
    return grams


def _write_fit_group(output, names, gram, keys, entries, counts, maxima, identities):
    hessian = gram.hessian.detach().cpu().contiguous()
    gram.hessian = None
    inputs = torch.cat(gram.prefix).detach().contiguous()
    gram.prefix = None
    maximum = gram.maximum.item()
    require(isfinite(maximum)
            and bounded_cpu_float32_isfinite(hessian, max_scratch_bytes=FINITE_SCRATCH_BYTES)
            and bounded_cpu_float32_isfinite(inputs, max_scratch_bytes=FINITE_SCRATCH_BYTES),
            f"nonfinite fit capture for {names}")
    identity = tensor_identity(hessian)
    max_file = 0
    for name in names:
        key = keys[name]
        digest = SerializedEntryDigest()
        path = write_activation_cache_entry(output / "inputs", key, inputs, source=cache.SOURCE,
            durable=True, serialized_digest=digest, hessian=hessian, count=gram.count, max_abs=maximum)
        release_activation_cache_file_pages(path, expected_stat=path.stat(), durable=False)
        entries[key] = dict(path=str(path.relative_to(output)), sha256=digest.hexdigest())
        counts[key], maxima[key], identities[key] = gram.count, maximum, identity
        max_file = max(max_file, digest.bytes)
    return max_file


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
    cache.write_hessian_reference(validation, descriptor)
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
                                           resource_check=guard.check)
        receipt = owner.authenticate_complete_source()
        source_files = {row["name"]: row["sha256"] for row in receipt["verified_files"]}
        require_hessian_source(plan, expected, source_files)
        modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
        layers, keys, shapes = _capture_roster(plan, topology, profile, modules)
        sizes = [4 * cols * (cols + max_rows) + 16384 for _, cols in shapes.values()]
        required = sum(sizes) + max(sizes) + (64 << 20)
        require(disk_usage(output).free >= required, f"insufficient disk space for fit Hessians: need {required} bytes")
        traces = _fit_route_tensors(plan, spec, base, output, fit, modules)
        entries, counts, maxima, identities = {}, {}, {}, {}
        max_file = 0
        for offset in range(0, len(layers), width):
            lease.require_unchanged()
            grams = _fit_chunk(model, fit, layers[offset:offset+width], traces, max_rows, guard)
            while grams:
                names, gram = grams.popitem()
                cols = gram.hessian.shape[0]
                # CPU copy/prefix cat plus bounded aminmax finite-check scratch.
                write_scratch = 4 * cols * (cols + min(gram.count, max_rows)) + FINITE_SCRATCH_BYTES
                guard.check("before fit Hessian writes", reserve_bytes=write_scratch)
                size = _write_fit_group(output, names, gram, keys, entries, counts, maxima, identities)
                del gram
                max_file = max(max_file, size)
            if fit.is_cuda:
                torch.cuda.empty_cache()
            guard.check("after fit Hessian pass")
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
