"""Build a bounded wire shard in the serving producer and read it in the HF capture image."""
from collections import defaultdict
from pathlib import Path

from .activation_operators import grid_activation_contract, requires_input_global_scale
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from .pact_campaign_io import bind_source, campaign_fit_draw, campaign_json, require_hessian_source, measured_environment, pin, read_pin, require, write, require_spark_host
from .pact_campaign_plan import _head_source, producer_blocks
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


def _dense_partitions(config, owner, runtime, rows, *, source):
    from tessera.export_serving import (
        GLM_HEAD, construction_entry, output_partitions, partition_members, source_padding_rows, vllm_module_name,
    )

    census = construction_entry(config["architectures"])
    sizes = output_partitions(census, owner) if census else None
    # The census lists ParallelLMHead separately from the Linear output sizes.
    head = False
    if not sizes and census and len(rows) == 1 and next(iter(rows)) == GLM_HEAD == owner + ".weight":
        from .model_profiles import detect_profile
        # The pinned mapper matches the dot before the weight suffix.
        profile = detect_profile(str(source), config=config)
        head = (vllm_module_name(census, GLM_HEAD).removesuffix(".weight") == runtime
                and _head_source(source, profile) == GLM_HEAD
                and any(row["class"] == "ParallelLMHead" and row["prefix_pattern"] == runtime
                        for row in census["offered_non_linear"]))
    require(sizes or head, f"construction census lacks output partitions for {owner}")
    members = list(rows)
    return partition_members(owner, members, rows, sizes, padding_rows=source_padding_rows(owner, members, config))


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
        parts = _dense_partitions(model, owner, plan["runtime_modules"][block["module"]], rows, source=source)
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
                records.append(dict(make_unit_record(wire, identity, filename=filename),
                                    rel_path=filename, source_wire_sha256=ref["sha256"]))
            catalog[fmt][name] = records[0] if len(records) == 1 else records
    result = write(output, "wire-shard.json", codec.encoded(dict(inputs=spec, catalog=catalog)))
    write(output, "wire-shard.pin.json", codec.encoded(result))


def scored_wires(weights, formats, spec, base):
    import torch
    from tessera.tensor_digest import tensor_identity
    from tessera.unit_artifact import read_unit_artifact

    ref = spec["wire_shard"]
    root = pin(base, ref).path.resolve().parent
    shard = read_pin(base, ref)
    plan = read_pin(base, spec["plan_inputs"])
    for key in ("block", "start", "end", "plan_inputs", "topology", "source_files", "fit_ids", "calibration",
                "hessian_reference", "input_scales", "environment"):
        require(spec.get(key) == shard["inputs"].get(key), f"wire producer and B2 differ on {key}")
    if plan["stacks"]:
        for key in ("route_capture", "routing_traces"):
            require(spec[key]["sha256"] == shard["inputs"][key]["sha256"], f"wire producer and B2 differ on {key}")
    catalog = shard["catalog"]
    source_keys = plan["source_keys"]
    renders, cells = {}, defaultdict(dict)
    for name, weight in weights.items():
        original = tensor_identity(weight)
        for fmt in formats:
            parts = wire_roles(catalog[fmt][name])
            decoded, digests = [], []
            offset = 0
            for record in parts:
                identity = record["identity"]
                actual = original
                if len(parts) > 1:
                    section = identity["dense_slice"]
                    count = section["source_rows"]
                    require(section["row_offset"] == offset and section["padding_rows"] == 0
                            and section["tensor"] == source_keys[name],
                            f"noncontiguous or different dense slice for {name}")
                    actual = tensor_identity(weight.narrow(0, offset, count))
                    offset += count
                path = root / record["file"]
                raw = path.read_bytes()
                digest = bytes_sha256hex(raw)
                require(identity["source"] == actual and digest == record["source_wire_sha256"] == record["blob_sha256"]
                        and len(raw) == record["blob_bytes"], f"wire differs from native source or cache for {name}")
                decoded.append(read_unit_artifact(raw, device=weight.device).to(weight.dtype))
                digests.append(digest)
                record.update(file=str(path), rel_path=str(path))
            require(len(parts) == 1 or offset == weight.shape[0], f"incomplete wire slices for {name}")
            renders[name, fmt] = decoded[0] if len(parts) == 1 else torch.cat(decoded)
            cells[name][fmt] = dict(shape=list(weight.shape), wire_sha256=role_digest(digests))
    return renders, cells, catalog
