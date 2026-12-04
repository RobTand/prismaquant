"""Plan PACT research menus from checkpoint headers, the profile and the Tessera producer."""
from collections import defaultdict
from dataclasses import asdict
from fnmatch import fnmatchcase
from functools import lru_cache
from math import prod

from .source_read_plan import read_artifact_header
from .lane_declarations import load_lane_spec
from .model_profiles import detect_profile
from .pact_v2_schedule_builder import BlockTopology, build_sequential_topology
from .tessera_export_surface import tessera_surface
from .tessera_plan_writer import parse_entry

from .pact_campaign_io import read_json, read_pin, require, write
from .digests import DIRECT_ASCII_STRICT as codec


def format_entry(fmt):
    kind, choice = parse_entry("campaign menu", fmt)
    if kind != "tessera":
        raise ValueError(f"unsupported Tessera choice {fmt}")
    grid, rung, _, activation = choice
    result = {"grid": grid, "q256": rung}
    if activation is not None:
        result["activation_contract"] = activation
    return result


@lru_cache(maxsize=4096)
def rank_shape(fmt, shape, degree, axis, structure):
    from tessera.serving.scheme import require_full_activation_k

    from .activation_operators import candidate_activation
    from .tessera_formats import parse_tessera_format_name
    from .tessera_menu import shard_shape, tessera_tp_legal

    family, rung = parse_tessera_format_name(fmt)
    legal, reason = tessera_tp_legal(family, rung, shape, tp_degree=degree, parallel_kind=axis,
                                     structure=structure, require_attested_world=True)
    if not legal:
        raise ValueError(reason)
    if operator := candidate_activation(fmt):
        require_full_activation_k(fmt, operator, degree > 1 and axis == "row")
    return shard_shape(shape, degree, axis)


def plan(spec, base, output):
    degree = spec["tensor_parallel"]
    require(type(degree) is int and degree > 0, "tensor_parallel must be a positive integer")
    model = base / spec["model"]
    config = read_json((model / "config.json").read_bytes())
    profile = detect_profile(str(model), config=config)
    structure = profile.structure_spec()
    if structure is None or not structure.pact.declared:
        raise ValueError(f"{profile.name} has no declared PACT scope")
    lane = load_lane_spec(spec["lane"])
    if lane.export_container != "tessera":
        raise ValueError(f"unsupported PACT campaign lane {lane.id}")
    placement = None
    if degree > 1:
        from .serving_profile_data import load_serving_profile_metadata

        placement = load_serving_profile_metadata(spec["serving_profile"]).tensor_parallel
        require(placement.world_size == degree, "serving profile and campaign world sizes differ")
    surface = tessera_surface()
    _, dense, packed, routed = surface.quantizable(model)
    header = read_artifact_header(model)
    sizes = {k: row["data_offsets"][1] - row["data_offsets"][0] for k, row in header.items()}
    fixed = {}
    for pattern in spec.get("fixed_bf16", ()):
        matches = [k for k in dense if fnmatchcase(k, pattern)]
        if not matches or fixed.keys() & set(matches):
            raise ValueError(f"empty or overlapping fixed BF16 group {pattern}")
        for k in matches:
            if header[k]["dtype"] != "BF16" or sizes[k] != 2 * prod(dense[k]):
                raise ValueError(f"expected a two-byte source tensor at {k}")
            fixed[k] = sizes[k]
    manifest = {profile.to_vllm_internal_name(profile.live_to_recipe_name(k.removesuffix(".weight"))):
                "PASSTHROUGH" for k in fixed}
    disk = {}
    shared = {}
    if offload := spec.get("disk_offload"):
        from .pact_campaign_offload import shared_files

        index, files = shared_files(offload, base, {k: header[k] for k in fixed})
        shared = dict(weight_map=index, files=files)
        disk = {profile.to_vllm_internal_name(profile.live_to_recipe_name(k.removesuffix(".weight"))): size
                for k, size in fixed.items()}
    require(not manifest.keys() & spec.get("fixed_wire_manifest", {}).keys(), "fixed frame overlaps BF16 passthrough")
    manifest.update(spec.get("fixed_wire_manifest", {}))
    menus = spec["candidate_formats"]
    entries = {fmt: format_entry(fmt) for formats in menus.values() for fmt in formats}
    groups = defaultdict(dict)
    passthrough = {}
    source_keys = {}
    source_shapes = {}
    for tensor, shape in dense.items():
        name = tensor.removesuffix(".weight")
        recipe = profile.live_to_recipe_name(name)
        if tensor in fixed or profile.is_pinned_name(recipe) or surface.MOE_ROUTER.fullmatch(tensor):
            passthrough[tensor] = "PASSTHROUGH"
            continue
        group = structure.fused_group_for(recipe) or recipe
        groups[group][recipe] = prod(shape)
        source_keys[recipe] = tensor
        source_shapes[recipe] = tuple(shape)
    stacks = {**dict.fromkeys(surface.expert_stacks(routed), surface.MOE_SOURCE_UNPACKED),
              **dict.fromkeys(surface.packed_expert_stacks(packed), spec.get("packed_source_layout"))}
    requests = {k: dict(entries[menus["routed_moe"][0]], source_layout=layout) for k, layout in stacks.items()}
    projected = surface.project_expert_plan({**routed, **packed}, config, requests)["stacks"]
    layouts = {}
    for stack, record in projected.items():
        group = profile.live_to_recipe_name(stack)
        layouts[group] = {"source": stack, "source_layout": record["source_layout"]}
        for unit in record["units"]:
            name = profile.live_to_recipe_name(unit["tensor"].removesuffix(".weight"))
            source_shapes[name] = unit["rows"], unit["cols"]
            groups[group][name] = prod(source_shapes[name])

    fixed_entries = {}
    for module, fmt in spec.get("fixed_wire_manifest", {}).items():
        if module not in groups or fmt not in entries:
            raise ValueError(f"unknown fixed frame {module}/{fmt}")
        if module in layouts:
            layout = layouts[module]
            fixed_entries[layout["source"]] = dict(entries[fmt], source_layout=layout["source_layout"])
        else:
            fixed_entries.update({source_keys[unit]: entries[fmt] for unit in groups[module]})
        del groups[module]
    rank_shapes = {}
    fused = {g.target_suffix: g.member_suffixes for g in structure.fused_groups}
    layers = defaultdict(list)
    for group, weights in groups.items():
        rel = group.removeprefix(profile.body_layer_prefix() + ".")
        layer, role = rel.split(".", 1)
        members = tuple(weights)
        if role in fused:
            members = tuple(group.removesuffix(role) + suffix for suffix in fused[role])
            if set(members) != weights.keys():
                raise ValueError(f"incomplete fused group {group}")
        category = "routed_moe" if group in layouts else "dense"
        formats = menus.get(role, menus[category])
        if placement:
            local = {}
            for unit in members:
                axis = placement.kind_for(unit)
                if splits := structure.pact.tp_splits_for_role(unit.rsplit(".", 1)[-1]):
                    require(splits == (degree if axis == "row" else 1), f"PACT/serving K split differs for {unit}")
                allowed = {}
                for fmt in formats:
                    try:
                        allowed[fmt] = rank_shape(fmt, source_shapes[unit], degree, axis, category)
                    except ValueError:
                        continue
                formats = [fmt for fmt in formats if fmt in allowed]
                require(formats, f"no contract-supported TP{degree} candidate for {group}/{unit}")
                local[unit] = allowed[formats[0]]
            rank_shapes.update(local)
        candidates = tuple((fmt, fmt) for fmt in formats)
        require(candidates and len(candidates) == len(set(candidates)), f"empty or duplicate menu for {group}")
        block = BlockTopology(int(layer), role, group, members, group, group, candidate_formats=candidates)
        layers[int(layer)].append(block)
    count = config.get("text_config", config)["num_hidden_layers"]
    if set(layers) != set(range(count)):
        raise ValueError("the block roster differs from the source layer count")
    ordered = [sorted(layers[i], key=lambda b: b.module) for i in range(count)]
    quantized_sources = set(source_keys.values()) | set(packed) | set(routed)
    fixed = {k: size for k, size in sizes.items() if k not in quantized_sources}
    # Headers give a source estimate. Pricing replaces it with unique live storage on each rank.
    resident = (sum(fixed.values()) - sum(disk.values()),) if degree == 1 else tuple(read_pin(base, spec["fixed_resident_by_rank"]))
    require(len(resident) == degree and all(type(n) is int and n >= 0 for n in resident), "invalid rank placement")
    topology = build_sequential_topology(ordered, lambda a, b: f"{a.group_name}->{b.group_name}",
                                         fixed_resident=resident, fixed_wire_manifest=manifest, fixed_wire=spec.get("fixed_wire", 0) + sum(disk.values()),
                                         disk_offload_bytes=disk)
    write(output, "topology.json", codec.encoded(asdict(topology)))
    write(output, "plan_inputs.json", codec.encoded(dict(profile=profile.name, pact=asdict(structure.pact),
        lane=lane.id, model=str(model.resolve()), tensor_parallel=degree, rank_shapes=rank_shapes,
        shared_files=shared, format_entries=entries, fixed_entries=fixed_entries, passthrough=passthrough, fixed_source_bytes=fixed,
        source_keys=source_keys, stacks=layouts, quantizable_params=sum(sum(group.values()) for group in groups.values()))))


def export_plan(spec, base, output):
    """Expand one solver assignment to the complete producer plan in checkpoint names."""
    inputs = read_pin(base, spec["plan_inputs"])
    topology = read_pin(base, spec["topology"])
    assignment = read_pin(base, spec["assignment"])
    entries = dict(inputs["passthrough"], **inputs["fixed_entries"])
    expected = {unit for block in topology["blocks"] for unit in block["members"]}
    require(assignment.keys() == expected, "export assignment differs from planned members")
    for block in topology["blocks"]:
        fmts = {assignment[unit] for unit in block["members"]}
        require(len(fmts) == 1 and fmts <= {fmt for _, fmt in block["candidate_formats"]},
                f"export assignment outside menu for {block['module']}")
        entry = inputs["format_entries"][fmts.pop()]
        if stack := inputs["stacks"].get(block["module"]):
            entries[stack["source"]] = dict(entry, source_layout=stack["source_layout"])
        else:
            entries.update({inputs["source_keys"][unit]: entry for unit in block["members"]})
    tessera_surface().validate_serving_plan(entries)
    write(output, "plan.json", codec.encoded(entries))
    if shared := inputs["shared_files"]:
        write(output, "body-plan.json", codec.encoded({k: v for k, v in entries.items() if k not in shared["weight_map"]}))
