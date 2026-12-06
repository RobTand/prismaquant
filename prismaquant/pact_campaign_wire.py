"""Build a bounded wire shard in the serving producer and read it in the HF capture image."""
from collections import defaultdict
from pathlib import Path

from .activation_operators import grid_activation_contract, requires_input_global_scale
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from .pact_campaign_io import bind_source, campaign_fit_draw, campaign_json, require_hessian_source, measured_environment, pin, read_pin, require, write, require_spark_host
from .pact_campaign_plan import output_head_tensor, producer_blocks
from .pact_campaign_io import qualified_image, role_digest, wire_roles


def shard_roster(plan, topo, spec):
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different wire topology")
    block, = [b for b in producer_blocks(plan, topo) if b["module"] == spec["block"]]
    start, end = spec["start"], spec["end"]
    require(0 <= start < end <= len(block["members"]), "invalid wire shard bounds")
    return block, block["members"][start:end], [fmt for _, fmt in block["candidate_formats"]]


def campaign_source(plan, spec, base, output):
    from tessera.serving_parts import source_identity
    from tessera.source_digest_cache import SourceDigestCache

    path = Path(spec["source_digest_cache"])
    path.mkdir(exist_ok=True, parents=True)
    source = Path(plan["model"])
    cache = SourceDigestCache(path, source=source)
    identity = source_identity(source, workers=1, digest_cache=cache)
    bind_source(plan, identity, read_pin(base, spec["source_files"]))
    write(output, "source_digest_receipt.json", codec.encoded(cache.receipt()))
    return identity


def wire_shard(spec, base, output, *, device="cuda"):
    require_spark_host()
    from tessera.export import ActivationSource
    from .tessera_reuse_authority import CANONICAL_CAPTURE
    from .tessera_serving_runtime_pin import require_pinned_tessera_runtime

    plan = read_pin(base, spec["plan_inputs"])
    measured_environment(plan, spec, "serving")
    require_pinned_tessera_runtime()
    if plan.get("environment"):
        qualified_image(plan, spec["image"])
    block, members, formats = shard_roster(plan, read_pin(base, spec["topology"]), spec)
    hessian = pin(base, spec["hessian_reference"])
    require(hessian.path.name.endswith(".references.json") and file_sha256hex(hessian.path) == hessian.sha256,
            "expected a pinned fit Hessian reference")
    activation = ActivationSource.from_capture(hessian.path, canonical_capture=CANONICAL_CAPTURE)
    with activation.hessians as owner:
        require(owner.document_sha256 == hessian.sha256, "opened Hessian reference differs from pin")
        require_hessian_source(plan, read_pin(base, spec["source_files"]), owner.canonical_manifest()["identity"]["source_files"])
        _, calibration = campaign_fit_draw(plan, spec, base)
        require(all(k in activation.provenance and activation.provenance[k] == v for k, v in calibration.items()),
                "wire capture and native calibration differ")
        _encode_wire_shard(plan, spec, base, output, device, block, members, formats, activation)


def _dense_partitions(config, owner, runtime, rows, *, head_tensor):
    from tessera.export_serving import (
        construction_entry, mapped_head_owner, offered_head_owners, output_partitions, partition_members,
        source_padding_rows,
    )

    census = construction_entry(config["architectures"])
    sizes = output_partitions(census, owner) if census else None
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


def _encode_wire_shard(plan, spec, base, output, device, block, members, formats, activation):
    from safetensors import safe_open
    from tessera.cached_unit import make_unit_record
    from tessera.export import encode_linear_planes
    from tessera.export_serving import cached_input_identity, grid_for, packed_expert_weight
    from tessera.wire_recipes import served_recipe

    source = Path(plan["model"])
    from .pact_campaign_io import loader_inventory
    loader_inventory(source, readonly=True)
    model = campaign_json((source/"config.json").read_bytes())
    source_map = campaign_source(plan, spec, base, output)["tensors"]
    partitions = defaultdict(list)
    scales = {}
    if block["module"] not in plan["stacks"]:
        keys = [plan["source_keys"][n] for n in members]
        rows = {}
        for key in keys:
            with safe_open(source/source_map[key], framework="pt", device="cpu") as handle:
                rows[key] = handle.get_slice(key).get_shape()[0]
        owner = plan["producer_modules"][block["module"]]
        parts = _dense_partitions(model, owner, plan["runtime_modules"][block["module"]], rows,
                                 head_tensor=output_head_tensor(plan))
        for part in parts:
            require(not part.padding_rows, f"{owner} needs padded source wires")
            partitions[part.tensor].append(part)
        if len(parts) > len(keys):
            from tessera.cached_unit import dense_role_input_identity, dense_role_name, encoding_input_identity
            from tessera.export_serving import read_input_scales, validate_nvfp4_dense_input_scales

            for fmt in formats:
                entry = plan["format_entries"][fmt]
                operator = grid_activation_contract(entry["grid"], entry.get("activation_contract"))
                if requires_input_global_scale(operator):
                    ref = pin(base, spec["input_scales"])
                    inputs, digest = read_input_scales(ref.path)
                    require(digest == ref.sha256, "dense slice input scales differ")
                    scales[fmt] = validate_nvfp4_dense_input_scales(
                        {owner: keys}, {}, inputs, ref.path, operators=dict.fromkeys(keys, operator))[owner]
    catalog = defaultdict(dict)
    rank_roles = []
    for i, name in enumerate(members):
        routed = plan["expert_units"].get(name)
        tensor = routed["tensor"] if routed else plan["source_keys"][name]
        source_tensor = routed["source_tensor"] if routed else tensor
        with safe_open(source/source_map[source_tensor], framework="pt", device="cpu") as handle:
            weight = handle.get_tensor(source_tensor)
            if routed:
                weight = packed_expert_weight(weight, routed)
            weight = weight.to(device).contiguous()
        for fmt in formats:
            entry = plan["format_entries"][fmt]
            grid, rate = grid_for(entry["grid"]), entry["q256"]
            recipe = served_recipe(grid, rate, "routed_moe" if routed else "dense")
            extra = activation.for_unit(tensor, weight.shape[-1], device, scale_plane=recipe.scale_plane)
            records = []
            for j, part in enumerate(partitions.get(tensor, [None])):
                sliced = part is not None and part.source_rows != weight.shape[0]
                role_weight = weight.narrow(0, part.row_offset, part.source_rows) if sliced else weight
                wire_name = dense_role_name(part, weight.shape[0]) if sliced else tensor
                if sliced:
                    inputs = encoding_input_identity(role_weight, part.tensor, grid, rate, activation=activation)
                    identity = dense_role_input_identity(inputs, part, weight.shape[0], input_global_scale=scales.get(fmt))
                else:
                    identity = cached_input_identity(None, role_weight, tensor, routed, grid, rate, activation=activation)
                wire = encode_linear_planes(role_weight.float(), grid=grid, q256=rate, name=wire_name,
                    body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
                    window_seed=recipe.window_seed, window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma,
                    verify=True, **extra)[0].blob
                filename = f"{i}-{j}-{fmt}.tessera"
                ref = write(output, filename, wire)
                record = dict(make_unit_record(wire, identity, filename=filename), rel_path=filename, source_wire_sha256=ref["sha256"])
                if plan["tensor_parallel"] > 1:
                    role = dict(role=routed["projection"] if routed else part.role, tensor=tensor, rows=role_weight.shape[0],
                                source_rows=weight.shape[0], cols=weight.shape[1], cached_blob_sha256=ref["sha256"])
                    rank_roles.append((name, role, record))
                records.append(record)
            catalog[fmt][name] = records[0] if len(records) == 1 else records
    if rank_roles:
        _capture_rank_sizes(plan, block["module"], output, rank_roles)
    result = write(output, "wire-shard.json", codec.encoded(dict(inputs=spec, catalog=catalog)))
    write(output, "wire-shard.pin.json", codec.encoded(result))


def stage1_wire_catalog(spec, base, plan):

    ref = spec["wire_shard"]
    root = pin(base, ref).path.resolve().parent
    shard = read_pin(base, ref)
    for key in ("block", "start", "end", "plan_inputs", "topology", "source_files", "fit_ids", "calibration",
                "hessian_reference", "input_scales", "environment"):
        require(spec.get(key) == shard["inputs"].get(key), f"wire producer and B2 differ on {key}")
    if plan["stacks"]:
        for key in ("route_capture", "routing_traces"):
            require(spec[key]["sha256"] == shard["inputs"][key]["sha256"], f"wire producer and B2 differ on {key}")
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


def scored_wires(weights, formats, root, catalog, source_keys, identities):
    import torch
    from tessera.tensor_digest import tensor_identity
    renders, cells = {}, defaultdict(dict)
    for name, weight in weights.items():
        if name not in identities:
            identities[name] = tensor_identity(weight)
        original = identities[name]
        for fmt in formats:
            parts = wire_roles(catalog[fmt][name])
            decoded, digests = [], []
            offset = 0
            for record in parts:
                identity = record["identity"]
                role_weight, actual = weight, original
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
                path = root / record["file"]
                raw = path.read_bytes()
                digest = bytes_sha256hex(raw)
                require(identity["source"] == actual and digest == record["source_wire_sha256"] == record["blob_sha256"]
                        and len(raw) == record["blob_bytes"], f"wire differs from native source or cache for {name}")
                decoded.append(_decode_role(raw, role_weight, identity.get("recipe", {})))
                del raw
                digests.append(digest)
                record.update(file=str(path), rel_path=str(path))
            require(len(parts) == 1 or offset == weight.shape[0], f"incomplete wire slices for {name}")
            renders[name, fmt] = decoded[0] if len(parts) == 1 else torch.cat(decoded)
            cells[name][fmt] = dict(shape=list(weight.shape), wire_sha256=role_digest(digests))
    return renders, cells
