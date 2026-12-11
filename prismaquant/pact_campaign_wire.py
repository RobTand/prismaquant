"""Encode a bounded wire shard and verify its receipt in the capture image."""
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import ExitStack, contextmanager
from itertools import batched, groupby
from pathlib import Path
import os

from .activation_operators import grid_activation_contract, requires_input_global_scale
from .wire_producer_contract import PRODUCER_IMAGE_ENV, TESSERA_PRODUCER_TARGET, WIRE_GPU_ARCH, wire_producer_images
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .io_engine import ENGINE
from .pact_campaign_io import bind_source, campaign_fit_draw, campaign_json, require_fit_calibration, shard_suffix, require_hessian_source, measured_environment, pin, read_pin, require, write, require_spark_host
from .pact_campaign_plan import output_head_tensor, producer_blocks
from .pact_campaign_io import WIRE_PLACEMENT, require_worker_host, qualified_image, role_digest, wire_roles


def shard_roster(plan, topo, spec):
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different wire topology")
    block, = [b for b in producer_blocks(plan, topo) if b["module"] == spec["block"]]
    start, end = spec["start"], spec["end"]
    require(0 <= start < end <= len(block["members"]), "invalid wire shard bounds")
    return block, block["members"][start:end], [fmt for _, fmt in block["candidate_formats"]]


def campaign_rosters(plan, topology, spec, stage):
    fields = {"block", "start", "end"}
    if stage == "Stage 1":
        fields.add("wire_shard")
    if "shards" not in spec:
        return [(spec, *shard_roster(plan, topology, spec))]
    require(not fields & spec.keys(), f"bundled {stage} has single shard fields")
    items = spec["shards"]
    require(isinstance(items, list) and items, f"empty or invalid {stage} shards")
    common = {k: v for k, v in spec.items() if k != "shards"}
    rosters, seen = [], set()
    for item in items:
        require(isinstance(item, dict) and item.keys() == fields, f"invalid {stage} sub-shard")
        sub_spec = common | item
        block, members, formats = shard_roster(plan, topology, sub_spec)
        require(len(set(members)) == len(members) and seen.isdisjoint(members), f"overlapping {stage} shard members")
        require(stage != "wire-shard" or block["module"] not in plan["stacks"], "bundled wire shard contains a MoE stack")
        seen.update(members)
        rosters.append((sub_spec, block, members, formats))
    return rosters


def campaign_source(plan, spec, base, output, *, receipt=True):
    """Identify the source checkpoint and bind it to the plan. A teacher reload identifies it again
    (``receipt=False``): the job's one digest receipt is already written."""
    from tessera.serving_parts import source_identity
    from tessera.source_digest_cache import SourceDigestCache

    path = Path(spec["source_digest_cache"])
    path.mkdir(exist_ok=True, parents=True)
    source = Path(plan["model"])
    cache = SourceDigestCache(path, source=source)
    identity = source_identity(source, workers=1, digest_cache=cache)
    bind_source(plan, identity, read_pin(base, spec["source_files"]))
    if receipt:
        write(output, "source_digest_receipt.json", codec.encoded(cache.receipt()))
    return identity


@contextmanager
def _wire_activation(plan, spec, base, *, mtp=False):
    from tessera.export import ActivationSource
    from .pact_campaign_io import read_tensors
    from .pact_campaign_fisher import validate_diags
    from .tessera_reuse_authority import CANONICAL_CAPTURE

    prefix = "mtp_" if mtp else ""
    hessian = pin(base, spec[prefix + "hessian_reference"])
    require(hessian.path.name.endswith(".references.json") and file_sha256hex(hessian.path) == hessian.sha256,
            "expected a pinned fit Hessian reference")
    ref = spec.get(prefix + "hout_diags")
    require(prefix + "hout_diags" not in spec or isinstance(ref, dict), "invalid hout_diags pin")
    settings = {}
    if ref is not None:
        require(hasattr(ActivationSource, "hout_identity"),
                "hout_diags requires a Tessera ActivationSource with output row weights")
        settings["hout_diags"] = read_tensors(base, ref)
    activation = ActivationSource.from_capture(hessian.path, canonical_capture=CANONICAL_CAPTURE, **settings)
    with activation.hessians as owner:
        require(owner.document_sha256 == hessian.sha256, "opened Hessian reference differs from pin")
        identity = owner.canonical_manifest()["identity"]
        require_hessian_source(plan, read_pin(base, spec["source_files"]), identity["source_files"])
        require(identity.get("hout_diag_sha256") == (ref["sha256"] if ref else None),
                "hout_diags differ from the Hessian capture")
        if ref is not None:
            validate_diags(settings["hout_diags"], identity["units"])
        _, calibration = campaign_fit_draw(plan, spec, base)
        require_fit_calibration(plan, activation.provenance, calibration)
        yield activation


def _expected_wire_producer(plan, spec):
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    environment = spec.get("environment") or {}
    images = wire_producer_images(plan.get("environment"), environment)
    platform = spec.get("producer_platform", "aarch64-cuda")
    if images:
        require(platform in images and "producer_platform" in spec and spec["image"] == images[platform],
                "wire producer image differs from the platform pin")
    else:
        require("producer_platform" not in spec and (not environment or spec["image"] == environment["serving"]["image"]),
                "wire producer differs from the single campaign image")
    pin = load_tessera_serving_runtime_pin()
    return dict(platform=platform, image=spec["image"], gpu_arch=WIRE_GPU_ARCH[platform],
                tessera_commit=pin.producer_commit, contract_sha256=pin.contract_sha256)


def _wire_provenance(plan, spec):
    from .tessera_serving_runtime_pin import require_pinned_tessera_runtime

    images = wire_producer_images(plan.get("environment"), spec.get("environment"))
    if images:
        require(spec.get("producer_platform") in images, "missing wire producer platform")
        require_worker_host(WIRE_PLACEMENT[spec["producer_platform"]])
    else:
        require("producer_platform" not in spec, "unbound wire producer platform")
        require_spark_host()
    measured_environment(plan, spec, "producer" if images else "serving")
    require_pinned_tessera_runtime()
    if plan.get("environment"):
        qualified_image(plan, spec["environment"]["serving"]["image"])
    if not images and PRODUCER_IMAGE_ENV not in os.environ:
        return None  # Historical single-image jobs.
    import tessera
    import torch
    from tessera.serving.backend import probed_platform_token

    expected = _expected_wire_producer(plan, spec)
    require(Path(tessera.__file__).resolve() == TESSERA_PRODUCER_TARGET / "tessera/__init__.py",
            "wire producer imported Tessera outside the pinned source mount")
    require(torch.cuda.device_count() == 1, "wire producer requires one visible GPU")
    observed = dict(expected, image=os.environ.get(PRODUCER_IMAGE_ENV), gpu_arch=probed_platform_token(torch=torch))
    require(observed == expected, "wire producer image or GPU differs from the campaign")
    return observed


def wire_shard(spec, base, output, *, device="cuda"):
    plan = read_pin(base, spec["plan_inputs"])
    producer = _wire_provenance(plan, spec)
    rosters = campaign_rosters(plan, read_pin(base, spec["topology"]), spec, "wire-shard")
    bundled = "shards" in spec
    require(not bundled or not (output.parent.is_symlink() or output.is_symlink()), "bundle output directory must not be a symlink")
    with _wire_activation(plan, spec, base) as activation:
        checkpoint = _wire_checkpoint(plan, spec, base, output)
        refs = []
        for sub, block, members, formats in rosters:
            directory = output / shard_suffix(sub) if bundled else output
            require(not bundled or not directory.is_symlink(), "wire shard directory must not be a symlink")
            ref = _encode_wire_shard(plan, sub, base, directory, device, block, members, formats, activation,
                                     checkpoint=checkpoint, producer=producer)
            refs.append(dict(ref, path=str(directory.relative_to(output) / ref["path"])))
        if bundled:
            ref = write(output, "bundle.json", codec.encoded(dict(shards=refs)))
            write(output, "bundle.pin.json", codec.encoded(ref))


def _dense_partitions(config, owner, runtime, rows, *, head_tensor):
    from tessera.export_serving import (
        MTP_TENSOR, construction_owner, mapped_head_owner, offered_head_owners, output_partitions,
        partition_members, source_padding_rows,
    )

    census = construction_owner(config)(owner)
    sizes = output_partitions(census, owner) if census else None
    if (sizes is not None and MTP_TENSOR.match(owner) and owner.endswith(".self_attn.qkv_proj")
            and len(sizes) == len(rows) + 1):
        sizes = sizes[:-1]
    if head_tensor in rows:
        require(rows.keys() == {head_tensor} and head_tensor == owner + ".weight"
                and mapped_head_owner(census, head_tensor, offered_head_owners(census)) == runtime,
                f"construction census differs from the output head plan for {owner}")
    else:
        require(sizes, f"construction census lacks output partitions for {owner}")
    members = list(rows)
    return partition_members(owner, members, rows, sizes, padding_rows=source_padding_rows(owner, members, config))


def _capture_rank_sizes(plan, module, output, pending):
    from .pact_campaign_io import runtime_command

    entries = {record["file"]: dict(unit=unit, role=role) for unit, role, record in pending}
    geometry = dict(tensor_parallel=plan["tensor_parallel"],
                    rank_shapes={unit: plan["rank_shapes"][unit] for unit, _, _ in pending})
    sizes = runtime_command(["-m", "tools.pact_runtime_rank_frames", "role-rank-sizes"],
                            dict(plan=geometry, module=module, root=str(output), entries=entries))
    for _, _, record in pending:
        record["rank_blob_bytes"] = sizes[record["file"]]


def _wire_checkpoint(plan, spec, base, output):
    from .pact_campaign_io import loader_inventory

    source = Path(plan["model"])
    loader_inventory(source, readonly=True)
    return campaign_json((source / "config.json").read_bytes()), campaign_source(plan, spec, base, output)["tensors"]


def _dense_roles(plan, spec, base, module, shapes, model, formats, *,
                 owner=None, runtime=None, format_entries=None):
    from tessera.export_serving import read_input_scales, validate_nvfp4_dense_input_scales

    rows = {key: shape[0] for key, shape in shapes.items()}
    owner = plan["producer_modules"][module] if owner is None else owner
    runtime = plan["runtime_modules"][module] if runtime is None else runtime
    entries = plan["format_entries"] if format_entries is None else format_entries
    parts = _dense_partitions(model, owner, runtime, rows, head_tensor=output_head_tensor(plan))
    partitions, scales = defaultdict(list), {}
    for part in parts:
        require(not part.padding_rows, f"{owner} needs padded source wires")
        partitions[part.tensor].append(part)
    if len(parts) > len(rows):
        for fmt in formats:
            entry = entries[fmt]
            operator = grid_activation_contract(entry["grid"], entry.get("activation_contract"))
            if requires_input_global_scale(operator):
                ref = pin(base, spec["input_scales"])
                inputs, digest = read_input_scales(ref.path)
                require(digest == ref.sha256, "dense slice input scales differ")
                scales[fmt] = validate_nvfp4_dense_input_scales(
                    {owner: list(rows)}, {}, inputs, ref.path, operators=dict.fromkeys(rows, operator))[owner]
    return partitions, scales


def _wire_chunks(units, shapes, plane_count):
    # Budget a source and FP32 weight, plus a full Hessian and LDL factor per plane.
    chunk, size = [], 0
    for i, tensor, routed in units:
        rows, cols = (routed["rows"], routed["cols"]) if routed else shapes[tensor]
        cost = 8 * (rows * cols + plane_count * cols * cols)
        if chunk and (len(chunk) == 16 or size + cost > (512 << 20)):
            yield chunk
            chunk, size = [], 0
        chunk.append((i, tensor, routed))
        size += cost
    if chunk:
        yield chunk


def _weighted_slice(activation, tensor, part, parent_rows, encoding_identity):
    """Only a producer that prices the same rows can attest their cache identity."""
    from inspect import signature
    from tessera.tensor_digest import tensor_identity

    if getattr(activation, "hout_diags", None) is None:
        return {}
    require(all({"row_slice", "parent_rows"} <= signature(fn).parameters.keys() for fn in
                (activation.for_unit, activation.hout_identity, encoding_identity)),
            f"{tensor}: weighted dense row slices require Tessera row_slice support")
    rows = (part.row_offset, part.source_rows)
    key = activation.unit_name(tensor)
    wanted = tensor_identity(activation.hout_diags[key].narrow(0, *rows))
    settings = {"row_slice": rows, "parent_rows": parent_rows}
    require(activation.hout_identity(key, **settings) == wanted, f"{tensor}: wrong hout_diag slice identity")
    return settings


def _encode_chunk(chunk, read, device, recipes, planes, activation, partitions, scales, submit, *, file_prefix=""):
    from tessera.cached_unit import dense_role_input_identity, dense_role_name, encoding_input_identity
    from tessera.export import encode_linears_planes
    from tessera.export_serving import cached_input_identity, split_by_shared_schedule

    prepared = {fmt: defaultdict(list) for fmt in recipes}
    for i, tensor, routed in chunk:
        weight = read(tensor, routed).to(device).contiguous()
        rows, cols = weight.shape
        whole_settings = None
        for j, part in enumerate(partitions.get(tensor, (None,))):
            sliced = part is not None and (part.row_offset != 0 or part.source_rows != rows)
            settings = _weighted_slice(activation, tensor, part, rows, encoding_input_identity) if sliced else {}
            if settings or whole_settings is None:
                extras = {plane: activation.for_unit(tensor, cols, device, scale_plane=plane, **settings) for plane in planes}
                if not settings:
                    whole_settings = extras
            else:
                extras = whole_settings
            role = weight.narrow(0, part.row_offset, part.source_rows) if sliced else weight
            name = dense_role_name(part, rows) if sliced else tensor
            fp32 = role.float()
            rank_role = dict(role=routed["projection"] if routed else part.role, tensor=tensor,
                             rows=len(role), source_rows=rows, cols=cols)
            for f, (fmt, (grid, rate, recipe)) in enumerate(recipes.items()):
                if sliced:
                    inputs = encoding_input_identity(role, tensor, grid, rate, activation=activation, **settings)
                    identity = dense_role_input_identity(inputs, part, rows, input_global_scale=scales.get(fmt))
                else:
                    identity = cached_input_identity(None, role, tensor, routed, grid, rate, activation=activation)
                item = ((i, f, j), name, identity, rank_role)
                prepared[fmt][role.shape].append((item, fp32, extras[recipe.scale_plane]))

    for fmt, shapes in prepared.items():
        grid, rate, recipe = recipes[fmt]
        for group in shapes.values():
            for schedule in split_by_shared_schedule(group):
                for indices in batched(schedule, 16):
                    items, weights, extras = zip(*(group[k] for k in indices))
                    encoded = encode_linears_planes(weights, names=[item[1] for item in items],
                        per_unit=[dict(extra) for extra in extras], grid=grid, q256=rate, body=recipe.body,
                        span=recipe.span, scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
                        window_seed=recipe.window_seed, window_sigma=recipe.window_sigma,
                        channel_sigma=recipe.channel_sigma, verify=True)
                    for (key, _, identity, rank_role), frame in zip(items, encoded, strict=True):
                        i, _, j = key
                        submit(key, rank_role, f"{file_prefix}{i}-{j}-{fmt}.tessera", frame[0].blob, identity)
                    del encoded, frame


def _write_role(output, filename, blob, identity):
    from tessera.cached_unit import make_unit_record

    ref = write(output, filename, blob)
    return dict(make_unit_record(blob, identity, filename=filename), rel_path=filename, source_wire_sha256=ref["sha256"])


@contextmanager
def _wire_writer(output, results):
    pending = {}
    queued_bytes = 0

    def collect(*, block):
        nonlocal queued_bytes
        if block:
            wait(pending, return_when=FIRST_COMPLETED)
        for future in tuple(pending):
            if future.done():
                key, rank_role, size = pending.pop(future)
                results[key] = rank_role, future.result()
                queued_bytes -= size

    def submit(key, rank_role, filename, blob, identity):
        nonlocal queued_bytes
        size = len(blob)
        collect(block=False)
        while pending and (len(pending) >= 32 or queued_bytes + size > (256 << 20)):
            collect(block=True)
        future = ENGINE.submit(_write_role, output, filename, blob, identity)
        pending[future] = key, rank_role, size
        queued_bytes += size

    try:
        yield submit
        while pending:
            collect(block=True)
    finally:
        wait([future for future in pending if not future.cancel()])


def _encode_wire_shard(plan, spec, base, output, device, block, members, formats, activation, *, checkpoint=None, producer=None):
    from safetensors import safe_open
    from tessera.export_serving import grid_for, packed_expert_weight
    from tessera.wire_recipes import served_recipe

    model, source_map = checkpoint or _wire_checkpoint(plan, spec, base, output)
    module = block["module"]
    kind = "routed_moe" if module in plan["stacks"] else "dense"
    recipes = {}
    for fmt in formats:
        entry = plan["format_entries"][fmt]
        grid, rate = grid_for(entry["grid"]), entry["q256"]
        recipes[fmt] = grid, rate, served_recipe(grid, rate, kind)
    require(len(recipes) == len(formats), "duplicate wire format")
    planes = tuple(dict.fromkeys(recipe.scale_plane for _, _, recipe in recipes.values()))
    by_source = defaultdict(list)
    for i, name in enumerate(members):
        routed = plan["expert_units"].get(name)
        tensor = routed["tensor"] if routed else plan["source_keys"][name]
        by_source[routed["source_tensor"] if routed else tensor].append((i, tensor, routed))

    source = Path(plan["model"])
    results = {}
    with _wire_writer(output, results) as submit:
        if kind == "dense":
            with ExitStack() as stack:
                files = {file: stack.enter_context(safe_open(source / file, framework="pt", device="cpu"))
                         for file in dict.fromkeys(source_map[key] for key in by_source)}
                shapes = {key: files[source_map[key]].get_slice(key).get_shape() for key in by_source}
                parts, scales = _dense_roles(plan, spec, base, module, shapes, model, formats)
                def read(tensor, routed):
                    return files[source_map[tensor]].get_tensor(tensor)
                for chunk in _wire_chunks((u for units in by_source.values() for u in units), shapes, len(planes)):
                    _encode_chunk(chunk, read, device, recipes, planes, activation, parts, scales, submit)
        else:
            for key, units in by_source.items():
                with safe_open(source / source_map[key], framework="pt", device="cpu") as handle:
                    packed = handle.get_tensor(key)
                    for chunk in _wire_chunks(units, {}, len(planes)):
                        _encode_chunk(chunk, lambda _, unit: packed_expert_weight(packed, unit), device,
                                      recipes, planes, activation, {}, {}, submit)
                    del packed

    catalog, rank_roles = defaultdict(dict), []
    for (i, f), keys in groupby(sorted(results), key=lambda key: key[:2]):
        name = members[i]
        records = []
        for key in keys:
            role, record = results[key]
            if plan["tensor_parallel"] > 1:
                rank_roles.append((name, dict(role, cached_blob_sha256=record["source_wire_sha256"]), record))
            records.append(record)
        catalog[formats[f]][name] = records[0] if len(records) == 1 else records
    if rank_roles:
        _capture_rank_sizes(plan, module, output, rank_roles)
    shard = dict(inputs=spec, catalog=catalog)
    if producer is not None:
        shard["producer"] = producer
    result = write(output, "wire-shard.json", codec.encoded(shard))
    write(output, "wire-shard.pin.json", codec.encoded(result))
    return result


def wire_mtp(spec, base, output, *, device="cuda"):
    """Encode planned mtp.layers.* fixed-format wires against their canonical MTP Hessian reference."""
    from safetensors import safe_open
    from tessera.export_serving import grid_for, packed_expert_weight
    from tessera.wire_recipes import served_recipe
    from .pact_campaign_plan import format_entry
    from .tessera_serving_runtime_pin import require_pinned_tessera_runtime

    require_spark_host()
    plan = read_pin(base, spec["plan_inputs"])
    mtp_plan = plan.get("mtp_plan")
    require(mtp_plan, "wire-mtp requires mtp_plan in plan_inputs")
    read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different MTP wire topology")
    measured_environment(plan, spec, "serving")
    require_pinned_tessera_runtime()
    if plan.get("environment"):
        qualified_image(plan, spec["image"])
    with _wire_activation(plan, spec, base, mtp=True) as activation:
        model, source_map = _wire_checkpoint(plan, spec, base, output)
        source = Path(plan["model"])
        catalog = defaultdict(dict)
        for mod_idx, (module, fmt) in enumerate(sorted(mtp_plan["formats"].items())):
            members = mtp_plan["members"][module]
            kind = "routed_moe" if module in mtp_plan["stacks"] else "dense"
            entry = format_entry(fmt)
            grid, rate = grid_for(entry["grid"]), entry["q256"]
            recipes = {fmt: (grid, rate, served_recipe(grid, rate, kind))}
            planes = (recipes[fmt][2].scale_plane,)
            by_source = defaultdict(list)
            for i, name in enumerate(members):
                routed = mtp_plan["expert_units"].get(name)
                tensor = routed["tensor"] if routed else mtp_plan["source_keys"][name]
                by_source[routed["source_tensor"] if routed else tensor].append((i, tensor, routed))
            results = {}
            prefix = f"mtp-{mod_idx}-"
            with _wire_writer(output, results) as submit:
                if kind == "dense":
                    with ExitStack() as stack:
                        files = {file: stack.enter_context(safe_open(source / file, framework="pt", device="cpu"))
                                 for file in dict.fromkeys(source_map[key] for key in by_source)}
                        shapes = {key: files[source_map[key]].get_slice(key).get_shape() for key in by_source}
                        parts, scales = _dense_roles(
                            plan, spec, base, module, shapes, model, [fmt],
                            owner=module, runtime=mtp_plan["runtime_modules"][module],
                            format_entries={fmt: entry})
                        def read(tensor, _routed):
                            return files[source_map[tensor]].get_tensor(tensor)
                        for chunk in _wire_chunks((u for units in by_source.values() for u in units), shapes, len(planes)):
                            _encode_chunk(chunk, read, device, recipes, planes, activation, parts, scales, submit,
                                          file_prefix=prefix)
                else:
                    for key, units in by_source.items():
                        with safe_open(source / source_map[key], framework="pt", device="cpu") as handle:
                            packed = handle.get_tensor(key)
                            for chunk in _wire_chunks(units, {}, len(planes)):
                                _encode_chunk(chunk, lambda _, unit: packed_expert_weight(packed, unit), device,
                                              recipes, planes, activation, {}, {}, submit, file_prefix=prefix)
                            del packed
            for (i, _), keys in groupby(sorted(results), key=lambda key: key[:2]):
                name = members[i]
                records = [results[key][1] for key in keys]
                catalog[fmt][name] = records[0] if len(records) == 1 else records
    result = write(output, "wire-shard.json", codec.encoded(dict(inputs=spec, catalog=catalog)))
    write(output, "wire-shard.pin.json", codec.encoded(result))
    return result


def stage1_wire_catalog(spec, base, plan, *, diags=None):

    ref = spec["wire_shard"]
    root = pin(base, ref).path.resolve().parent
    shard = read_pin(base, ref)
    for key in ("block", "start", "end", "plan_inputs", "topology", "source_files", "fit_ids", "calibration",
                "hessian_reference", "input_scales", "environment", "fit_trace", "gate_trace", "hout_diags", "moe_hessian_eps"):
        require(spec.get(key) == shard["inputs"].get(key), f"wire producer and B2 differ on {key}")
    if wire_producer_images(plan.get("environment"), spec.get("environment")) or "producer" in shard or "producer_platform" in shard["inputs"]:
        require(shard.get("producer") == _expected_wire_producer(plan, shard["inputs"]), "wire producer receipt differs")
    if plan["stacks"]:
        for key in ("route_capture", "routing_traces"):
            require(spec[key]["sha256"] == shard["inputs"][key]["sha256"], f"wire producer and B2 differ on {key}")
    from tessera.tensor_digest import tensor_identity
    if "hout_diags" in spec and diags is None:
        from .pact_campaign_io import read_tensors
        diags = read_tensors(base, spec["hout_diags"])
    expected = {}
    for group in shard["catalog"].values():
        for member, record in group.items():
            for role in wire_roles(record):
                identity = role["identity"]
                want = None
                if diags is not None:
                    tensor = (plan["expert_units"][member]["tensor"] if member in plan["expert_units"]
                              else plan["source_keys"][member])
                    vector = diags[tensor.removesuffix(".weight")]
                    part = identity.get("dense_slice", {})
                    bounds = (part.get("row_offset", 0), part.get("source_rows", len(vector)))
                    if (member, bounds) not in expected:
                        expected[member, bounds] = tensor_identity(vector.narrow(0, *bounds))
                    want = expected[member, bounds]
                require((identity.get("calibration") or {}).get("hout_diag") == want,
                        f"{member}: wire output Fisher identity differs from the campaign")
    return root, shard["catalog"]


STAGE1_TILE_ELEMENTS = 1 << 24


def _decode_role(raw, weight, recipe):
    from tessera.unit_artifact import parse_unit_artifact, read_unit_artifact, reconstruct_unit

    if weight.numel() <= STAGE1_TILE_ELEMENTS or recipe.get("body") != "window":
        return read_unit_artifact(raw, device=weight.device).to(weight.dtype)
    from tessera.slicing import shard_granularity, slice_unit

    parsed = parse_unit_artifact(raw, device=weight.device)
    require((parsed.manifest.geometry.rows, parsed.manifest.geometry.columns) == tuple(weight.shape),
            "wire geometry differs from native weight")
    granularity, _ = shard_granularity(parsed)
    rows = max(1, STAGE1_TILE_ELEMENTS // (weight.shape[1] * granularity)) * granularity
    result = weight.new_empty(weight.shape)
    for start in range(0, weight.shape[0], rows):
        stop = min(start + rows, weight.shape[0])
        unit = slice_unit(parsed, rows=(start, stop))
        result[start:stop].copy_(reconstruct_unit(unit, parsed.forests, parsed.code))
    return result


#: Wire bytes read and hashed ahead of the serial GPU decode. A larger wire is read only when the
#: decode asks for it, inside the per-role staging that ``stage1_space`` charges.
STAGE1_WIRE_READ_AHEAD = 256 << 20


def scored_wires(weights, formats, root, catalog, source_keys, identities):
    """Decode each pinned wire in order while the IO engine reads and hashes the next ones."""
    import torch
    from tessera.tensor_digest import tensor_identity
    from .io_engine import FixedBudget, ReadEntry, read_stream
    roles = []
    for name, weight in weights.items():
        if name not in identities:
            identities[name] = tensor_identity(weight)
        for fmt in formats:
            parts = wire_roles(catalog[fmt][name])
            offset = 0
            for record in parts:
                identity = record["identity"]
                role_weight, actual = weight, identities[name]
                if len(parts) > 1:
                    section = identity["dense_slice"]
                    count = section["source_rows"]
                    require(section["row_offset"] == offset and section["padding_rows"] == 0
                            and section["tensor"] == source_keys[name],
                            f"noncontiguous or different dense slice for {name}")
                    role_weight = weight.narrow(0, offset, count)
                    section_key = (name, offset, count)
                    if section_key not in identities:
                        identities[section_key] = tensor_identity(role_weight)
                    actual = identities[section_key]
                    offset += count
                require(identity["source"] == actual and record["source_wire_sha256"] == record["blob_sha256"],
                        f"wire differs from native source or cache for {name}")
                roles.append((name, fmt, len(parts), record, role_weight))
            require(len(parts) == 1 or offset == weight.shape[0], f"incomplete wire slices for {name}")
    entries = [ReadEntry(key=(name, fmt, i), path=str(root / record["file"]), size=record["blob_bytes"],
                         limit=record["blob_bytes"], held_bytes=record["blob_bytes"],
                         expected_sha256=record["blob_sha256"], group=i,
                         decoder=lambda raw, receipt, staged: ((bytes(raw), receipt["sha256"]), None))
               for i, (name, fmt, _, record, _) in enumerate(roles)]
    renders, cells, decoded, digests = {}, defaultdict(dict), [], []
    largest = max((entry.size for entry in entries), default=0)
    budget = FixedBudget(buffer_bytes=max(STAGE1_WIRE_READ_AHEAD, largest), headroom=STAGE1_WIRE_READ_AHEAD)
    with read_stream(entries, budget=budget) as stream:
        for i, (name, fmt, count, record, role_weight) in enumerate(roles):
            (delivered,) = stream.take(i)
            raw, digest = delivered.value
            require(len(raw) == record["blob_bytes"], f"wire differs from native source or cache for {name}")
            decoded.append(_decode_role(raw, role_weight, record["identity"].get("recipe", {})))
            del raw, delivered
            stream.release()
            digests.append(digest)
            path = str(root / record["file"])
            record.update(file=path, rel_path=path)
            if len(decoded) == count:
                renders[name, fmt] = decoded[0] if count == 1 else torch.cat(decoded)
                cells[name][fmt] = dict(shape=list(weights[name].shape), wire_sha256=role_digest(digests))
                decoded, digests = [], []
    return renders, cells
