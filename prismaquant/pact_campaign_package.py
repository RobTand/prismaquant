"""Package replayed PACT campaigns into native Hugging Face revisions."""

from collections import defaultdict
from fractions import Fraction
from math import lcm
from pathlib import Path

from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_campaign_io import campaign_label, catalog_record, pin, read_pin, role_digest, wire_roles, write
from .pact_campaign_offload import bind_export
from .pact_campaign_plan import deployed, output_head_tensor
from .pact_campaign_report import catalog_frontier
from .pact_checkpoint_catalog import (
    CONFIG, EDITIONS, FILE, HEADS, INDEX, MANIFEST, SCHEMA, SENSITIVITY, SERVING, WEIGHT_INDEX,
    CheckpointCatalog, available_heads, require, tier_grid,
)
from .source_read_plan import read_safetensors_header, read_tensor_header, tensor_span
from .tessera_formats import parse_tessera_format_name


def _filename(block, fmt):
    family = "lm-head" if block == "lm-head" else f"block-{block}"
    name = f"{family}-{fmt.lower()}.safetensors"
    require(FILE.fullmatch(name) and len(name) <= 255, f"invalid shard coordinate {block}/{fmt}")
    return name


def _edition_prices(prices, schedule):
    by_member = {frozenset(members): module for module, members in prices["members"].items()}
    menus = defaultdict(dict)
    for options in schedule["blocks"]:
        for row in options:
            module = by_member[frozenset(row["assignment"])]
            fmt, = set(row["assignment"].values())
            resident, = row["resident_bytes"]
            require(fmt not in menus[module], "duplicate catalog block choice")
            menus[module][fmt] = row["wire_bytes"], resident, Fraction(row["loss"])
    require(menus.keys() == prices["members"].keys(), "catalog block prices have incomplete coverage")
    return menus


def _project_frontier(frontier, members, blocks, allowed, loss_scale, fixed_wire):
    candidates = []
    expected_units = {unit for units in members.values() for unit in units}
    for point in frontier["points"]:
        assignment = point["assignment"]
        require(assignment.keys() == expected_units, "frontier point has an incomplete block assignment")
        indices = bytearray()
        wire = loss = 0
        for block, menu in blocks.items():
            fmt, = {assignment[unit] for unit in members[block]}
            require(fmt in allowed[block], "frontier format is outside its edition menu")
            indices.append(sorted(menu).index(fmt))
            _, nbytes, _, ticks = menu[fmt]
            wire += nbytes
            loss += ticks
        require(wire + fixed_wire == point["wire_bytes"] and
                Fraction(loss, loss_scale) == Fraction(point["loss"], frontier["loss_scale"]),
                "catalog prices differ from replayed frontier point")
        resident, = point["resident_by_rank"]
        candidates.append((resident, loss, indices.hex()))
    result = []
    for row in sorted(candidates):
        if not result or row[1] < result[-1][1]:
            result.append(row)
    return result


def _campaign_prices(spec, base):
    require(spec["variants"].keys() == set(EDITIONS), "supply Blackwell and Universal reports")
    variants = {edition: catalog_frontier(base, spec["variants"][edition]) for edition in EDITIONS}
    black, _, _, provenance = variants["blackwell"]
    menus = {edition: _edition_prices(prices, schedule) for edition, (prices, schedule, _, _) in variants.items()}
    require(all(shared == provenance and prices["members"] == black["members"]
                and prices["fixed_frames"] == black["fixed_frames"] and prices["quantizable_params"] == black["quantizable_params"]
                for prices, _, _, shared in variants.values()), "editions have different Stage 0–2 inputs")
    for module, full in menus["blackwell"].items():
        expected = {fmt: row for fmt, row in full.items() if not fmt.startswith("TESSERA_E2M1_")}
        require(menus["universal"][module] == expected, "Universal must keep the measured Tessera-8 and Tessera-16 menu")
        require(all(parse_tessera_format_name(fmt)[0].base in {"E2M1", "E4M3", "BF16"} for fmt in full),
                f"unsupported edition format at {module}")
    return black, variants, menus, provenance


def _tensor_parts(checkpoint, mapping, keys):
    headers = {}
    parts = {}
    for name in sorted(keys):
        path = str(checkpoint / mapping[name])
        if path not in headers:
            headers[path] = read_safetensors_header(path)
        header, start, size = headers[path]
        parts[name] = (header[name], tensor_span(header, start, size, path, name))
    return parts


def _stable_shard(destination, parts):
    """Write a canonical safetensors header and stream the original tensor bytes."""
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (record, (_, begin, end)) in sorted(parts.items()):
        header[name] = dict(dtype=record["dtype"], shape=record["shape"],
                            data_offsets=[offset, offset + end - begin])
        offset += end - begin
    raw = codec.encoded(header)
    raw += b" " * (-len(raw) % 8)
    with destination.open("xb") as output:
        output.write(len(raw).to_bytes(8, "little"))
        output.write(raw)
        for _, (path, begin, end) in (parts[name] for name in sorted(parts)):
            with open(path, "rb") as source:
                source.seek(begin)
                remaining = end - begin
                while remaining:
                    chunk = source.read(min(remaining, 4 * 1024 * 1024))
                    require(chunk, f"short tensor read from {path}")
                    output.write(chunk)
                    remaining -= len(chunk)
    return offset


def _put_shard(root, recipe, name, parts, *, modules=None, groups=None, shared=None):
    path = root / name
    if shared is None:
        payload = _stable_shard(path, parts)
        digest = file_sha256hex(path)
    else:
        source = Path(shared["source"]).resolve(strict=True)
        digest = file_sha256hex(source)
        require(digest == shared["sha256"], f"host PLE shard differs at {name}")
        path.symlink_to(source)
        payload = sum(end - begin for _, (_, begin, end) in parts.values())
    modules = modules or {}
    passthrough = payload - sum(module.get("checkpoint_tensor_bytes", module["container_bytes"])
                                for module in modules.values())
    require(passthrough >= 0, f"wire manifest exceeds shard payload at {name}")
    recipe[name] = dict(tensors=sorted(parts), payload_bytes=payload, passthrough_bytes=passthrough,
                        modules=modules, groups=groups or {})
    return dict(sha256=digest, bytes=path.stat().st_size)


def _arm_variants(spec, base, root, recipe, priced, plan, topology, expected):
    from tessera.serving_parts import wire_input_scale_key

    inputs = priced["inputs"]
    inputs_root = Path(priced["input_directory"])
    catalog = read_pin(inputs_root, inputs["catalog"])
    require(catalog["plan_inputs"]["sha256"] == inputs["plan_inputs"]["sha256"], "wire catalog plan differs")
    shards, shared, config, quantization, manifest = {}, {}, None, None, None
    for arm in sorted(spec["exports"], key=lambda item: item["binding"]["sha256"]):
        checkpoint = (base / arm["checkpoint"]).resolve(strict=True)
        binding = read_pin(base, arm["binding"])
        require(binding["plan_inputs_sha256"] == inputs["plan_inputs"]["sha256"]
                and binding["source_files_sha256"] == catalog["source_files"]["sha256"], "export source differs from wire catalog")
        bind_export(checkpoint, plan, binding, composed=False)
        doc = read_pin(checkpoint, dict(path=MANIFEST, sha256=binding["manifest_sha256"]))
        current = read_pin(checkpoint, dict(path=CONFIG, sha256=binding["config_sha256"]))
        quant = current.pop("quantization_config")
        groups = quant.pop("config_groups")
        quant.pop("quant_method")
        gate = doc["serving_gate"]
        require(not gate["allow_unserveable"] and not gate["allow_unrouted"] and not gate["unserveable_overrides"]
                and not gate["unrouted"], "export contains an unadmitted Tessera module")
        common = dict(git=doc["git"], serving_gate={key: gate[key] for key in ("contract_version", "construction_census")},
                      requires_lanes=doc["requires_lanes"])
        require(config in (None, current) and quantization in (None, quant) and manifest in (None, common),
                "export config or serving admission differs across arms")
        config, quantization, manifest = current, quant, common
        deployed_modules, _ = deployed(plan, topology, doc)
        mapped = binding["tensors"]
        remainder = set(mapped)
        for block, info in deployed_modules.items():
            native = info["source_module"]
            original = doc["modules"][native]
            fmt = info["format"]
            frame = info["container_bytes"]
            expected_frame = priced["fixed_frames"][block] if block in priced["fixed_frames"] else (
                priced["frames"][f"{fmt}/{block}"]["container_bytes"])
            require(frame == expected_frame, f"export uses a different frame at {block}/{fmt}")
            for unit, role in zip(info["member_order"], info["source_roles"], strict=True):
                wires = wire_roles(catalog_record(catalog["catalog"], fmt, unit))
                require(role["cached_blob_sha256"] == role_digest([row["blob_sha256"] for row in wires]),
                        f"export used different cached wires at {unit}/{fmt}")
            group, = (key for key, row in groups.items() if row["targets"] == [native])
            wires = ({r["wire"] for r in original["roles"]} if original.get("structure") == "routed_moe"
                     else {native + ".wire_bytes"})
            scale_keys = {wire_input_scale_key(wire) for wire in wires}
            require(wires <= remainder and ("input_global_scale" not in original or scale_keys <= remainder),
                    f"missing wire or scale tensors at {block}/{fmt}")
            tensors = wires | (scale_keys & remainder)
            remainder.difference_update(tensors)
            coordinate = (block, fmt)
            if coordinate in expected and expected[coordinate] not in shards:
                name = expected[coordinate]
                parts = _tensor_parts(checkpoint, mapped, tensors)
                require(sum(parts[key][1][2] - parts[key][1][1] for key in wires) == frame,
                        f"export tensor spans differ from frame size at {block}/{fmt}")
                shards[name] = _put_shard(root, recipe, name, parts, modules={native: original},
                                          groups={group: groups[group]})
        require(len(groups) == len(deployed_modules), "unowned config groups in export")
        require(all(not name.endswith((".wire", ".wire_bytes")) for name in remainder), "unowned wire in export")
        if not shared:
            shared = _tensor_parts(checkpoint, mapped, remainder)
        require(shared.keys() == remainder, "passthrough tensor roster differs across exports")
    require(shards.keys() == set(expected.values()) and shared, "exports do not cover the complete wire and fixed inventory")
    return shards, shared, config, quantization, manifest


def _components(costs, fixed_floor, root, recipe, plan, shared, shards, fixed, config):
    groups = defaultdict(dict)
    head_tensor = output_head_tensor(plan) or "lm_head.weight"
    for name, row in shared.items():
        require("ngram_embedding" not in name, "host PLE leaked into the body export")
        filename = ("vision-00001.safetensors" if name.startswith("model.visual.") else
                    "mtp-00001.safetensors" if name.startswith("mtp.") else
                    "lm-head-bf16.safetensors" if name == head_tensor else "base-fixed.safetensors")
        groups[filename][name] = row
    require("base-fixed.safetensors" in groups, "missing fixed base tensors")
    for name, parts in groups.items():
        shards[name] = _put_shard(root, recipe, name, parts)
    ple = plan["shared_files"]
    ple_names = []
    by_file = defaultdict(set)
    if ple:
        for name, shard in ple["weight_map"].items():
            require("ngram_embedding" in name, "offload shard contains a non-PLE tensor")
            by_file[shard].add(name)
        require(by_file.keys() == ple["files"].keys(), "host PLE shard inventory differs")
        for name, ref in sorted(ple["files"].items()):
            require(FILE.fullmatch(name) and name.endswith(".safetensors") and name not in shards,
                    "invalid or conflicting PLE shard name")
            source = Path(ref["source"])
            names = by_file[name]
            require(read_tensor_header(source).keys() == names, f"host PLE shard roster differs at {name}")
            parts = _tensor_parts(source.parent, dict.fromkeys(names, source.name), names)
            shards[name] = _put_shard(root, recipe, name, parts, shared=ref)
            ple_names.append(name)
    components = dict(base=dict(shards=sorted(fixed | {name for name in groups if name.startswith(("base-", "lm-head-"))}),
                                resident_bytes=fixed_floor),
                      ple=dict(shards=ple_names, resident_bytes=0))
    require(costs.keys() == set(HEADS), "supply vision and MTP resident costs")
    for key in HEADS:
        name = f"{key}-00001.safetensors"
        present = name in shards
        require(type(costs[key]) is int and (costs[key] >= recipe[name]["payload_bytes"] > 0
                                          if present else costs[key] == 0),
                f"{key} resident cost and shard roster disagree")
        components[key] = dict(shards=[name] if present else [], resident_bytes=costs[key])
    require(tuple(bool(components[key]["shards"]) for key in HEADS) == available_heads(config),
            "optional shard inventory disagrees with the source config")
    return components


def _publish_revisions(output, catalog_root, catalog, recipe, choices, readme):
    upload = {}
    for name, choice in sorted(choices.items()):
        root = output / name
        root.mkdir()
        catalog.write_checkpoint(choice, recipe, root)
        for filename in catalog.selected_files(choice):
            (root / filename).symlink_to(Path("..", "catalog", filename))
        if name == "main":
            write(root, "README.md", readme)
            for filename in (INDEX, SENSITIVITY):
                path = root / filename
                path.parent.mkdir(exist_ok=True)
                path.symlink_to(Path(*[".."] * len(path.relative_to(root).parts), "catalog", filename))
        upload[name] = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())
    upload["catalog"] = sorted(str(path.relative_to(catalog_root)) for path in catalog_root.rglob("*") if path.is_file())
    write(output, "upload-plan.json", codec.encoded(dict(schema=f"{SCHEMA}.upload.v1", revisions=upload)))


def package_campaign(spec, base, output):
    """Stage the full catalog and exact loader files for each published revision."""
    priced, variants, menus, provenance = _campaign_prices(spec, base)
    inputs = priced["inputs"]
    inputs_root = Path(priced["input_directory"])
    plan = read_pin(inputs_root, inputs["plan_inputs"])
    topology = read_pin(inputs_root, inputs["topology"])
    require(plan["topology_sha256"] == inputs["topology"]["sha256"]
            and plan["tensor_parallel"] == 1 and plan["engine_options"].get("language_model_only") is True
            and not plan["engine_options"].get("speculative_config"), "catalog requires a text-only TP1 Stage 3 baseline")
    catalog_root = output / "catalog"
    catalog_root.mkdir()
    members = dict(sorted(priced["members"].items()))
    full = menus["blackwell"]
    scale = lcm(*(loss.denominator for menu in full.values() for _, _, loss in menu.values()))
    head = output_head_tensor(plan)
    def owner(module):
        units = members.get(module, plan["fixed_members"].get(module, ()))
        return "lm-head" if head and any(plan["source_keys"].get(unit) == head for unit in units) else module

    expected = {(module, fmt): _filename(owner(module), fmt) for module, menu in full.items() for fmt in menu}
    fixed = {(module, topology["fixed_wire_manifest"][module]): _filename(owner(module), topology["fixed_wire_manifest"][module])
             for module in priced["fixed_frames"]}
    require(len(set((expected | fixed).values())) == len(expected) + len(fixed), "shard filename collision")
    blocks = {module: {fmt: [expected[module, fmt], wire, resident, int(loss * scale)]
                       for fmt, (wire, resident, loss) in sorted(full[module].items())}
              for module in members}
    frontiers = {edition: _project_frontier(frontier, members, blocks, menus[edition], scale,
                                           sum(priced["fixed_frames"].values()))
                 for edition, (_, _, frontier, _) in variants.items()}
    fixed_floor, = variants["blackwell"][1]["fixed_resident"]
    require([fixed_floor] == variants["universal"][1]["fixed_resident"], "fixed resident floors differ")
    recipe = {}
    shards, shared, config, quant, manifest = _arm_variants(spec, base, catalog_root, recipe, priced, plan,
                                                          topology, expected | fixed)
    components = _components(spec["optional_resident_bytes"], fixed_floor, catalog_root, recipe, plan, shared,
                             shards, set(fixed.values()), config)
    assets = {}
    for name, ref in spec["assets"].items():
        require(FILE.fullmatch(name) and name not in {CONFIG, WEIGHT_INDEX, MANIFEST, SENSITIVITY, "README.md", *shards}
                and not name.endswith(".safetensors"), "invalid loader asset name")
        source = pin(base, ref)
        require(file_sha256hex(source.path) == source.sha256, f"loader asset differs at {name}")
        (catalog_root / name).symlink_to(source.path.resolve())
        assets[name] = dict(sha256=source.sha256, bytes=source.path.stat().st_size)
    sensitivity = codec.encoded(dict(schema=f"{SCHEMA}.sensitivity.v1", loss_scale=scale, blocks=blocks, shards=shards,
                                     frontiers=frontiers, components=components, assets=assets,
                                     quantizable_params=priced["quantizable_params"], total_unique_params=plan["total_unique_params"]))
    sref = write(catalog_root, SENSITIVITY, sensitivity)
    serving = dict(schema=f"{SCHEMA}.serving.v1", config=config, quantization=quant, manifest=manifest, shards=recipe)
    mref = write(catalog_root, SERVING, codec.encoded(serving))
    index = dict(schema=f"{SCHEMA}.index.v1", catalog_revision="catalog", sensitivity_sha256=sref["sha256"],
                 serving_sha256=mref["sha256"], stage0_2=provenance, tiers={})
    catalog = CheckpointCatalog(codec.encoded(index), sensitivity)
    choices = {}
    epsilon = Fraction(str(spec.get("epsilon", "0.0005")))
    for edition in EDITIONS:
        for vision in (False, True) if components["vision"]["shards"] else (False,):
            for mtp in (False, True) if components["mtp"]["shards"] else (False,):
                for label, (choice, card) in tier_grid(catalog, edition, vision=vision, mtp=mtp, epsilon=epsilon).items():
                    prefix = "" if card and edition == "blackwell" else f"{edition}-"
                    name = campaign_label(prefix + label + ("-vl" if vision else "") + ("-mtp" if mtp else ""))
                    choices[name] = choice
                    info = catalog.describe(choice, card_bytes=card)
                    del info["shards"]
                    index["tiers"][name] = info
    flagship = campaign_label(spec["flagship"])
    require(flagship in choices, "flagship must name a published tier")
    index["flagship"] = flagship
    readme = f"# Tessera checkpoint\n\nThe default revision is `{flagship}`. Use `--revision <tier>` to select another checkpoint.\n"
    write(catalog_root, INDEX, codec.encoded(index))
    catalog = CheckpointCatalog(codec.encoded(index), sensitivity)
    _publish_revisions(output, catalog_root, catalog, serving, choices | {"main": choices[flagship]}, readme.encode())
