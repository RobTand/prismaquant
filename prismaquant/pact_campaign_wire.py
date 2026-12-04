"""Build a bounded wire shard in the serving producer and read it in the HF capture image."""
from collections import defaultdict
from pathlib import Path

from .activation_operators import weight_format
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from .pact_campaign_io import campaign_json, measured_environment, pin, read_pin, require, write
from .pact_campaign_plan import producer_blocks
from .pact_campaign_io import qualified_image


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
    require(identity["files"] == read_pin(base, spec["source_files"]), "teacher checkpoint files differ")
    write(output, "source_digest_receipt.json", codec.encoded(cache.receipt()))
    return identity


def wire_shard(spec, base, output, *, device="cuda"):
    from safetensors import safe_open
    from tessera.cached_unit import make_unit_record
    from tessera.export import ActivationSource, encode_linear_planes
    from tessera.export_serving import cached_input_identity, grid_for, packed_expert_weight
    from tessera.serving.contract import construction_entry, output_partitions
    from tessera.serving.dense_ownership import partition_members, source_padding_rows
    from tessera.wire_recipes import served_recipe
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
    calibration = read_pin(base, spec["calibration"])
    require(all(activation.provenance[k] == calibration[k] for k in ("text_sha256", "fit_ids_sha256", "fit_tokens")),
            "wire capture and native calibration differ")
    source = Path(plan["model"])
    model = campaign_json((source/"config.json").read_bytes())
    source_map = campaign_source(plan, spec, base, output)["tensors"]
    if block["module"] not in plan["stacks"]:
        keys = [plan["source_keys"][n] for n in members]
        rows = {}
        for key in keys:
            with safe_open(source/source_map[key], framework="pt", device="cpu") as handle:
                rows[key] = handle.get_slice(key).get_shape()[0]
        owner = plan["producer_modules"][block["module"]]
        census = construction_entry(model["architectures"])
        sizes = output_partitions(census, owner) if census else None
        if plan.get("environment"):
            require(sizes, f"construction census lacks output partitions for {owner}")
        parts = partition_members(owner, keys, rows, sizes, padding_rows=source_padding_rows(owner, keys, model))
        require(all(p.row_offset == 0 and p.source_rows == rows[p.tensor] and p.padding_rows == 0 for p in parts),
                f"{owner} requires row-sliced producer cache units")
    catalog = defaultdict(dict)
    for name in members:
        routed = plan["expert_units"].get(name)
        tensor = routed["tensor"] if routed else plan["source_keys"][name]
        source_tensor = routed["source_tensor"] if routed else tensor
        with safe_open(source/source_map[source_tensor], framework="pt", device="cpu") as handle:
            weight = handle.get_tensor(source_tensor)
            if routed:
                weight = packed_expert_weight(weight, routed)
            weight = weight.to(device).contiguous()
        for fmt in formats:
            wfmt = weight_format(fmt)
            if name in catalog[wfmt]:
                continue
            entry = plan["format_entries"][fmt]
            grid, rate = grid_for(entry["grid"]), entry["q256"]
            recipe = served_recipe(grid, rate, "routed_moe" if routed else "dense")
            identity = cached_input_identity(None, weight, tensor, routed, grid, rate, activation=activation)
            extra = activation.for_unit(tensor, weight.shape[-1], device, scale_plane=recipe.scale_plane)
            wire = encode_linear_planes(weight.float(), grid=grid, q256=rate, name=tensor,
                body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
                window_seed=recipe.window_seed, window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma,
                verify=True, **extra)[0].blob
            filename = f"{len(catalog[wfmt])}-{wfmt}.tessera"
            ref = write(output, filename, wire)
            catalog[wfmt][name] = dict(make_unit_record(wire, identity, filename=filename),
                                       rel_path=filename, source_wire_sha256=ref["sha256"])
    result = write(output, "wire-shard.json", codec.encoded(dict(inputs=spec, catalog=catalog)))
    write(output, "wire-shard.pin.json", codec.encoded(result))


def scored_wires(weights, formats, spec, base):
    from tessera.tensor_digest import tensor_identity
    from tessera.unit_artifact import read_unit_artifact

    ref = spec["wire_shard"]
    root = pin(base, ref).path.resolve().parent
    shard = read_pin(base, ref)
    for key in ("block", "start", "end", "plan_inputs", "topology", "source_files", "fit_ids", "calibration",
                "hessian_reference", "input_scales", "environment"):
        require(spec.get(key) == shard["inputs"].get(key), f"wire producer and B2 differ on {key}")
    catalog = shard["catalog"]
    renders, cells = {}, defaultdict(dict)
    for name, weight in weights.items():
        original = tensor_identity(weight)
        for fmt in formats:
            key = name, weight_format(fmt)
            record = catalog[key[1]][name]
            if key not in renders:
                path = root / record["file"]
                raw = path.read_bytes()
                require(record["identity"]["source"] == original
                        and bytes_sha256hex(raw) == record["source_wire_sha256"] == record["blob_sha256"]
                        and len(raw) == record["blob_bytes"], f"wire differs from native source or cache for {name}")
                renders[key] = read_unit_artifact(raw, device=weight.device).to(weight.dtype)
                record.update(file=str(path), rel_path=str(path))
            cells[name][fmt] = dict(shape=list(weight.shape), wire_sha256=record["blob_sha256"])
    return renders, cells, catalog
