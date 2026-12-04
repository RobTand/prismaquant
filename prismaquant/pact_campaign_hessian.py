"""Capture the fit Hessians consumed by the PACT wire and arm exporters."""
from collections import defaultdict
from functools import partial
from importlib.metadata import version
from math import isfinite
from pathlib import Path

import torch
from safetensors import safe_open
from tessera.checkpoint_identity import SourceSnapshot
from tessera.export import HESSIAN_IDENTITY
from tessera.hessian_capture import LOAD_SCHEMA, MAX_METADATA_BYTES
from tessera.source_digest_cache import SourceDigestCache
from tessera.tensor_digest import tensor_identity

from . import tessera_calibration_cache as cache
from .activation_cache_io import SerializedEntryDigest, release_activation_cache_file_pages, write_activation_cache_entry
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex, indent2_json_file_bytes, is_sha256hex
from .exact_activation_contract import activation_cache_filename
from .pact_campaign_io import captured_trace, measured_environment, pin, pinned_snapshot, read_pin, require, write
from .pact_campaign_plan import producer_blocks
from .pact_campaign_probe import block_projections, native_teacher, projection_taps, read_tensors
from .source_read_plan import read_artifact_header
from .streaming_initialization import _prefix_layer_index
from .tensor_digests import token_ids_int32_sha256


def _capture_roster(plan, topology, profile, modules):
    header = read_artifact_header(plan["model"])
    layers, keys, shapes, filenames = defaultdict(list), {}, {}, set()
    for block in producer_blocks(plan, topology):
        name = block["module"]
        layer = block.get("layer_index", _prefix_layer_index(name, profile.body_layer_prefix() + "."))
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


def _fit_chunk(model, fit, chunk, traces, max_rows):
    dense, packed, grams = {}, {}, defaultdict(_FitGram)
    for layer in chunk:
        for projections, stack in layer:
            dense.update(projections)
            if stack is not None:
                module, groups = stack
                require(module in traces, "packed stack lacks a fit routing trace")
                packed[module] = groups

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
    expected = set(dense)
    for groups in packed.values():
        expected.update(n for experts in groups.values() for siblings in experts.values() for n in siblings)
    observed = {n for names, data in grams.items() if data.count for n in names}
    require(observed == expected, f"no fit rows for {sorted(expected - observed)[:3]}")
    return grams


def _write_fit_group(output, names, gram, keys, entries, counts, maxima, identities):
    hessian = gram.hessian.cpu()
    gram.hessian = None
    inputs = torch.cat(gram.prefix)
    maximum = gram.maximum.item()
    low, high = torch.aminmax(hessian)
    require(all(isfinite(v) for v in (low.item(), high.item(), maximum)) and torch.isfinite(inputs).all(),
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


def _publish_fit_reference(output, *, spec, calibration, counts, identities, census, manifest, max_file):
    output = output.resolve()
    meta = {name: torch.empty(item["shape"], dtype=torch.float32, device="meta") for name, item in identities.items()}
    policy = dict(schema=LOAD_SCHEMA, max_metadata_bytes=MAX_METADATA_BYTES, max_file_bytes=max_file,
                  max_hessian_bytes=max(h.nbytes for h in meta.values()))
    descriptor = cache.canonical_hessian_reference_descriptor(
        hessians=meta, counts=counts, identities=identities, provenance=dict(calibration, hessian_role="fit"),
        canonical_capture=dict(path=output / manifest["path"], sha256=manifest["sha256"]),
        census_path=output / census["path"], load_policy=policy)
    bound = max(census["byte_count"], manifest["byte_count"], len(indent2_json_file_bytes(descriptor)))
    require(bound <= MAX_METADATA_BYTES, "fit reference metadata exceeds Tessera's size limit")
    descriptor["load_policy"]["max_metadata_bytes"] = bound
    path = output / "hessian_capture.references.json"
    cache.write_hessian_reference(path, descriptor)
    ref = dict(path=path.name, sha256=file_sha256hex(path), byte_count=path.stat().st_size)
    write(output, "hessians.json", codec.encoded(dict(inputs=spec, capture_manifest=manifest, census=census,
                                                      hessian_reference=ref)))
    write(output, "hessian_capture.pin.json", codec.encoded(ref))


def capture_hessians(spec, base, output, *, device="cuda"):
    from .memory_management import CaptureMemoryGuard

    plan = read_pin(base, spec["plan_inputs"])
    topology = read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different Hessian topology")
    measured_environment(plan, spec, "capture")
    width, max_rows = spec.get("layers_per_pass", 2), spec.get("max_act_rows", 1)
    require(all(type(v) is int and v > 0 for v in (width, max_rows)), "invalid layers_per_pass or max_act_rows")
    calibration = read_pin(base, spec["calibration"])
    require(set(HESSIAN_IDENTITY) <= calibration.keys() and calibration.pop("hessian_role", "fit") == "fit",
            "missing Hessian calibration identity or conflicting hessian_role")
    fit = read_tensors(base, spec["fit_ids"])["input_ids"]
    require(fit.ndim == 2 and fit.numel() and fit.dtype in (torch.int32, torch.int64)
            and is_sha256hex(calibration["text_sha256"]) and type(calibration["fit_tokens"]) is int
            and calibration["fit_ids_sha256"] == token_ids_int32_sha256(fit)
            and calibration["fit_tokens"] == fit.numel(), "Hessian calibration differs from fit IDs")
    fit = fit.to(device=device, dtype=torch.long)

    source = Path(plan["model"])
    lease = SourceSnapshot(source, SourceDigestCache.fingerprint)
    files = cache.capture_source_files(source)
    for path in files:
        lease.watch(path)
    for row in plan["shared_files"].get("files", {}).values():
        path = Path(row["source"])
        for item in (path, path.parent / "row-binding.json", path.parent / "ngram.index.json"):
            lease.watch(item)
    model, profile, source_files = native_teacher(plan, spec, base, output, device=device)
    require(source_files == read_pin(base, spec["source_files"]), "Hessian source differs from pinned files")
    source_files = {**source_files, **{p.name: file_sha256hex(p) for p in files if p.name not in source_files}}
    modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
    layers, keys, shapes = _capture_roster(plan, topology, profile, modules)
    traces = _fit_route_tensors(plan, spec, base, output, fit, modules)
    guard = CaptureMemoryGuard(fit.device)
    entries, counts, maxima, identities = {}, {}, {}, {}
    max_file = 0
    for offset in range(0, len(layers), width):
        lease.require_unchanged()
        guard.check("before fit Hessian pass")
        grams = _fit_chunk(model, fit, layers[offset:offset+width], traces, max_rows)
        guard.check("before fit Hessian writes")
        while grams:
            names, gram = grams.popitem()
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
    census = write(output, "census.json", codec.encoded(dict(model=str(source), unit_shapes=shapes,
                    counts=counts, max_abs=maxima, **fields)))
    identity = cache.bind_capture_source(dict(schema=cache.SCHEMA, census_sha256=census["sha256"],
        calibration=calibration, max_act_rows=max_rows, storage_source=cache.SOURCE, units=shapes, **fields), source_files)
    manifest = cache.validate_capture_contract(dict(schema=cache.SCHEMA, status="complete", identity=identity, entries=entries))
    record = write(output, "capture_manifest.json", codec.encoded(manifest))
    return partial(_publish_fit_reference, spec=spec, calibration=calibration, counts=counts, identities=identities,
                   census=census, manifest=record, max_file=max_file)
