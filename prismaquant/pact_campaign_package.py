"""Package replayed PACT campaigns into a catalog and native Hugging Face revisions."""

from base64 import b64decode
from collections import defaultdict
from ctypes import c_float
from fractions import Fraction
from math import isfinite, lcm
from pathlib import Path
from struct import unpack
from tempfile import TemporaryDirectory

from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_campaign_io import campaign_json, campaign_label, catalog_record, loader_inventory, pin, pinned_bytes, read_pin, role_digest, wire_roles, write
from .pact_campaign_offload import passthrough_identity
from .pact_campaign_plan import checkpoint_parameter_counts, deployed, optional_component, output_head_tensor
from .pact_campaign_prices import frame_identity
from .pact_campaign_receipt import canonical_owners
from .pact_campaign_report import catalog_frontier
from .pact_checkpoint_catalog import (
    CONFIG, EDITIONS, FILE, HEADS, INDEX, LOADER_FILES, MANIFEST, QWEN_VL, REVISION_README, SCHEMA, SENSITIVITY, SERVING,
    UPLOAD_PLAN, WEIGHT_INDEX,
    CheckpointCatalog, available_heads, encode_block_menus, encode_choices, freeze_file, mtp_head_error,
    require, required_engine_args,
    tier_grid, verify_revision_trees,
)
from .source_read_plan import read_safetensors_header, read_tensor_header, tensor_span
from .tessera_formats import parse_tessera_format_name

def _head_filename(fmt):
    name = f"lm-head-{fmt.lower()}.safetensors"
    require(FILE.fullmatch(name) and len(name) <= 255, f"invalid output head format {fmt}")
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


def _project_frontier(frontier, members, blocks, allowed, loss_scale, fixed_wire, width):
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
        candidates.append((resident, loss, bytes(indices)))
    result = []
    for row in sorted(candidates):
        if not result or row[1] < result[-1][1]:
            result.append((*row[:2], encode_choices(row[2], width)))
    return result


def _campaign_prices(spec, base):
    require(spec["variants"].keys() == set(EDITIONS), "supply Blackwell and Universal reports")
    variants = {edition: catalog_frontier(base, spec["variants"][edition]) for edition in EDITIONS}
    black, _, _, provenance = variants["blackwell"]
    universal = variants["universal"][0]
    menus = {edition: _edition_prices(prices, schedule) for edition, (prices, schedule, _, _) in variants.items()}
    require(all(shared == provenance and prices["members"] == black["members"]
                and prices["fixed_frames"] == black["fixed_frames"] and prices["quantizable_params"] == black["quantizable_params"]
                for prices, _, _, shared in variants.values()), "editions have different Stage 0–2 inputs")
    topology = read_pin(Path(black["input_directory"]), black["inputs"]["topology"])
    roster = {block["module"]: {fmt for _, fmt in block["candidate_formats"]} for block in topology["blocks"]}
    require(roster.keys() == menus["blackwell"].keys(), "Blackwell block roster differs from topology")
    for module, full in menus["blackwell"].items():
        require(full.keys() == roster[module], f"Blackwell format menu differs from topology at {module}")
        expected = {fmt: row for fmt, row in full.items() if not fmt.startswith("TESSERA_E2M1_")}
        require(menus["universal"][module] == expected, "Universal must keep the measured Tessera-8 and Tessera-16 menu")
        require(all(parse_tessera_format_name(fmt)[0].base in {"E2M1", "E4M3", "BF16"} for fmt in full),
                f"unsupported edition format at {module}")
    common = ((module, fmt) for module, menu in menus["universal"].items() for fmt in menu)
    for module, fmt in (*common, *topology["fixed_wire_manifest"].items()):
        key = f"{fmt}/{module}"
        require(black["frames"][key] == universal["frames"][key], f"edition frame evidence differs at {key}")
    return black, variants, menus, provenance, topology


def _tensor_parts(checkpoint, mapping, keys, headers):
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


def _put_shard(root, recipe, name, parts, *, modules=None, groups=None, frozen=None):
    path = root / name
    if frozen is None:
        payload = _stable_shard(path, parts)
        path.chmod(0o444)
        frozen = dict(sha256=file_sha256hex(path), bytes=path.stat().st_size)
    else:
        payload = sum(end - begin for _, (_, begin, end) in parts.values())
    modules = modules or {}
    passthrough = payload - sum(module.get("checkpoint_tensor_bytes", module["container_bytes"])
                                for module in modules.values())
    require(passthrough >= 0, f"wire manifest exceeds shard payload at {name}")
    recipe[name] = dict(tensors=sorted(parts), payload_bytes=payload, passthrough_bytes=passthrough,
                        modules=modules, groups=groups or {})
    return frozen


def _module_tensors(name, module, scheme, checkpoint, mapped, remainder, headers):
    from tessera.metadata import module_activation_contract, requires_input_global_scale

    operator = module_activation_contract(module["family"], module, name)
    require(scheme["family"] == module["family"]
            and module_activation_contract(scheme["family"], scheme, name) == operator,
            f"activation contract differs between config and manifest at {name}")
    static = requires_input_global_scale(operator)
    routed = module.get("structure") == "routed_moe"
    roles = {row["wire"]: row for row in module["roles"]} if routed else {name + ".wire_bytes": module}
    require(not routed or len(roles) == len(module["roles"]), f"duplicate wire in routed module {name}")
    scales = {}
    for wire, row in roles.items():
        scale = (wire.removesuffix(".wire") + ".input_global_scale" if routed else name + ".trellis_input_global_scale")
        require(static == ("input_global_scale" in row) == (scale in remainder),
                f"input_global_scale differs from activation contract at {wire}")
        if static:
            scales[scale] = row
    tensors = roles.keys() | scales.keys()
    require(tensors <= remainder, f"missing wire or scale tensors at {name}")
    parts = _tensor_parts(checkpoint, mapped, tensors, headers)
    for key, owner in scales.items():
        record, (path, start, end) = parts[key]
        require(record["dtype"] == "F32" and record["shape"] == [1] and end - start == 4,
                f"{key} needs one F32 input_global_scale")
        with open(path, "rb") as source:
            source.seek(start)
            stored, = unpack("<f", source.read(4))
        declared = owner["input_global_scale"]
        require(type(declared) in (float, int) and isfinite(stored) and 0 < stored == declared,
                f"{key} differs from the manifest input_global_scale")
    return roles.keys(), tensors, parts


def _frame_scales(info):
    from tessera.metadata import requires_input_global_scale

    if not requires_input_global_scale(info["contract"]):
        return None
    if info.get("structure") != "routed_moe":
        return {"dense": info["input_global_scale"]}
    groups = defaultdict(list)
    for role in info["roles"]:
        scale = role["input_global_scale"]
        require(type(scale) in (float, int) and isfinite(scale) and scale > 0, "invalid routed activation scale")
        groups[role["group"]].append(scale)
    require(groups.keys() == {"w13", "w2"}, "incomplete routed activation scales")
    # The pinned routed loader rounds both reciprocals to FP32.
    return {group: c_float(1 / max(c_float(1 / value).value for value in values)).value
            for group, values in groups.items()}


def _producer_evidence(doc):
    from tessera.resident_pricing import is_rdna_pricing_backend

    gate = doc["serving_gate"]
    require(not any(gate[key] for key in ("allow_unserveable", "allow_unrouted", "unserveable_overrides",
                                         "unrouted", "research_selected_decoder_only")),
            "export contains an unadmitted Tessera module")
    lanes = doc["requires_lanes"]
    require(isinstance(lanes, list) and all(isinstance(lane, str) for lane in lanes)
            and len(set(lanes)) == len(lanes), "invalid producer lanes")
    platform = doc.get("target_platform")
    if "export_identity" in doc:
        options = doc["export_identity"]["options"]
        required = options.get("require_lane")
        require((required is None or isinstance(required, list) and all(isinstance(lane, str) for lane in required))
                and lanes == list(dict.fromkeys(required or [])) and platform == options.get("target_platform"),
                "producer lane or platform options differ from manifest")
    fit = doc["totals"].get("per_rank")
    require(fit is None or fit["tp_size"] == 1, "catalog per-rank fit must use TP1")
    moe = doc["routed_moe"]
    return dict(source=doc["source"], git=doc["git"], serving_gate=gate, requires_lanes=lanes,
                routed_moe={key: moe[key] for key in ("reason", "packed_source_tensors", "unpacked_source_tensors", "modules")},
                fp4_attested=doc["vllm_fp4_predicate"]["attested"], per_rank=fit is not None,
                pricing_backend=platform if is_rdna_pricing_backend(platform) else "cuda")


def _arm_variants(spec, base, root, recipe, priced, plan, topology, expected, fixed, fixed_floor, residency):
    inputs = priced["inputs"]
    inputs_root = Path(priced["input_directory"])
    catalog = read_pin(inputs_root, inputs["catalog"])
    require(catalog["plan_inputs"]["sha256"] == inputs["plan_inputs"]["sha256"], "wire catalog plan differs")
    shards, shared, config, quantization, manifest, arms = {}, None, None, None, None, []
    for arm in sorted(spec["exports"], key=lambda item: item["binding"]["sha256"]):
        checkpoint = (base / arm["checkpoint"]).resolve(strict=True)
        binding = read_pin(base, arm["binding"])
        require(binding["plan_inputs_sha256"] == inputs["plan_inputs"]["sha256"]
                and binding["source_files_sha256"] == catalog["source_files"]["sha256"], "export source differs from wire catalog")
        doc = read_pin(checkpoint, dict(path=MANIFEST, sha256=binding["manifest_sha256"]))
        current = read_pin(checkpoint, dict(path=CONFIG, sha256=binding["config_sha256"]))
        quant = current.pop("quantization_config")
        groups = quant.pop("config_groups")
        quant.pop("quant_method")
        common = _producer_evidence(doc)
        require(config in (None, current) and quantization in (None, quant) and manifest in (None, common),
                "export config or serving admission differs across arms")
        config, quantization, manifest = current, quant, common
        deployed_modules, _ = deployed(plan, topology, doc)
        require(len(groups) == len(deployed_modules), "unowned config groups in export")
        for block, info in deployed_modules.items():
            fmt = info["format"]
            price = priced["frames"][f"{fmt}/{block}"]
            expected_frame = priced["fixed_frames"][block] if block in priced["fixed_frames"] else price["container_bytes"]
            require(info["container_bytes"] == expected_frame, f"export uses a different frame at {block}/{fmt}")
            require(codec.encoded(frame_identity(info, _frame_scales(info))) == codec.encoded({
                key: price[key] for key in ("roles_sha256", "operative_scales")
            }), f"export frame identity differs from prices at {block}/{fmt}")
            for unit, role in zip(info["member_order"], info["source_roles"], strict=True):
                wires = wire_roles(catalog_record(catalog["catalog"], fmt, unit))
                require(role["cached_blob_sha256"] == role_digest([row["blob_sha256"] for row in wires]),
                        f"export used different cached wires at {unit}/{fmt}")
        arms.append((checkpoint, binding, doc, groups, deployed_modules))
    for checkpoint, binding, doc, groups, deployed_modules in arms:
        with TemporaryDirectory(prefix=".arm-", dir=root) as scratch:
            frozen = Path(scratch)
            for name, digest in binding["files"].items():
                require(FILE.fullmatch(name) and name.endswith(".safetensors"), "invalid export shard name")
                freeze_file(checkpoint / name, frozen / name, digest)
            if digest := binding["body_index_sha256"]:
                (frozen / WEIGHT_INDEX).write_bytes(pinned_bytes(checkpoint, dict(path=WEIGHT_INDEX, sha256=digest)))
            mapped = loader_inventory(frozen)
            require(mapped == binding["tensors"], "frozen arm tensor roster differs from export binding")
            remainder, headers = set(mapped), {}
            pending = {}
            for block, info in deployed_modules.items():
                native = info["source_module"]
                original = doc["modules"][native]
                fmt = info["format"]
                frame = info["container_bytes"]
                (group, scheme), = ((key, row) for key, row in groups.items() if row["targets"] == [native])
                wires, tensors, parts = _module_tensors(native, original, scheme["scheme"], frozen, mapped,
                                                        remainder, headers)
                remainder.difference_update(tensors)
                name = expected[block, fmt]
                require(sum(parts[key][1][2] - parts[key][1][1] for key in wires) == frame,
                        f"export tensor spans differ from frame size at {block}/{fmt}")
                if name not in shards:
                    pending[name] = (parts, {native: original}, {group: scheme})
            require(all(not name.endswith((".wire", ".wire_bytes", ".input_global_scale", ".trellis_input_global_scale"))
                        for name in remainder), "unowned wire or scale in export")
            identity = passthrough_identity(frozen, mapped, remainder)
            if shared is None:
                shared = identity
                parts = _tensor_parts(frozen, mapped, remainder, headers)
                payloads, components, mtp_duplicate = _components(
                    fixed_floor, root, recipe, plan, parts, mapped, set(fixed.values()), config, residency)
            require(shared == identity, "passthrough bytes differ across exports")
            for name, (parts, modules, schemes) in pending.items():
                shards[name] = _put_shard(root, recipe, name, parts, modules=modules, groups=schemes)
    require(shards.keys() == set(expected.values()), "exports do not cover the complete wire inventory")
    return shards | payloads, components, config, quantization, manifest, mtp_duplicate


def _optional_residency(spec, base, priced, variants):
    refs = spec["optional_resident_bytes"]
    require(refs.keys() == set(HEADS), "supply vision and MTP residency receipts or null")
    inputs = priced["inputs"]
    catalog = read_pin(Path(priced["input_directory"]), inputs["catalog"])
    baselines = {point["assignment_sha256"]: point["resident_by_rank"][0]
                 for _, _, frontier, _ in variants.values() for point in frontier["points"]}
    result = {}
    for component, ref in refs.items():
        if ref is None:
            continue
        row = read_pin(base, ref)
        binding = dict(basis="unique_cuda_resident_tensors", scope_digest=priced["scope_digest"],
                       plan_inputs_sha256=inputs["plan_inputs"]["sha256"], source_files_sha256=catalog["source_files"]["sha256"])
        require(row["schema"] == f"{SCHEMA}.optional_residency.v1" and row["component"] == component
                and all(row[key] == value for key, value in binding.items()),
                f"{component} resident receipt scope differs")
        assignment = row["baseline_assignment_sha256"]
        binding["body_assignment_sha256"] = assignment
        baseline = _census_resident(base, row["baseline_census"], binding, None)
        enabled = _census_resident(base, row["enabled_census"], binding, component)
        require(baselines.get(assignment) == baseline and enabled > baseline,
                f"{component} resident receipt does not reconcile to the text-only frontier")
        result[component] = dict(bytes=enabled - baseline, sha256=ref["sha256"])
    return result


def _census_resident(base, ref, binding, component):
    doc = read_pin(base, ref)
    require(all(doc[key] == value for key, value in binding.items()) and doc["component"] == component
            and type(doc["rank"]) is int and doc["rank"] == 0, "optional census scope or body assignment differs")
    backings, owners, total = set(), set(), 0
    for row in doc["backings"]:
        name, size = row["backing"], row["byte_count"]
        logical = canonical_owners(row)
        require(isinstance(name, str) and name and name not in backings and type(size) is int and size > 0
                and type(row["rank"]) is int and row["rank"] == 0 and logical
                and all(isinstance(key, str) and key for owner in logical for key in owner)
                and len(set(logical)) == len(logical) and owners.isdisjoint(logical),
                "invalid optional census backing")
        backings.add(name)
        owners.update(logical)
        total += size
    require(type(doc["resident_cuda_bytes"]) is int and 0 < total == doc["resident_cuda_bytes"],
            "optional census total differs from unique backings")
    return total


def _components(fixed_floor, root, recipe, plan, shared, mapped, fixed, config, residency):
    from tessera.grammar import vocab_parallel_rows

    groups, shards = defaultdict(dict), {}
    head_tensor = output_head_tensor(plan) or "lm_head.weight"
    for name, row in shared.items():
        require("ngram_embedding" not in name, "host PLE leaked into the body export")
        component = optional_component(name)
        filename = (f"{component}-00001.safetensors" if component else
                    "lm-head-bf16.safetensors" if name == head_tensor else "base-fixed.safetensors")
        groups[filename][name] = row
    require("base-fixed.safetensors" in groups, "missing fixed base tensors")
    for name, parts in groups.items():
        shards[name] = _put_shard(root, recipe, name, parts)
    ple = plan["shared_files"]
    ple_names, ple_params = [], 0
    by_file = defaultdict(set)
    if ple:
        for name, shard in ple["weight_map"].items():
            require("ngram_embedding" in name, "offload shard contains a non-PLE tensor")
            by_file[shard].add(name)
        require(by_file.keys() == ple["files"].keys(), "host PLE shard inventory differs")
        for name, ref in sorted(ple["files"].items()):
            require(FILE.fullmatch(name) and name.endswith(".safetensors") and name not in shards,
                    "invalid or conflicting PLE shard name")
            frozen = root / name
            record = freeze_file(Path(ref["source"]), frozen, ref["sha256"], ref.get("bytes"))
            names = by_file[name]
            headers = read_tensor_header(frozen)
            require(headers.keys() == names and all(row["dtype"] == "BF16" for row in headers.values()),
                    f"host PLE shard roster or dtype differs at {name}")
            parts = _tensor_parts(root, dict.fromkeys(names, name), names, {})
            shards[name] = _put_shard(root, recipe, name, parts, frozen=record)
            ple_params += sum(checkpoint_parameter_counts(headers).values())
            ple_names.append(name)
    components = dict(base=dict(shards=sorted(fixed | {name for name in groups if name.startswith(("base-", "lm-head-"))}),
                                resident_bytes=fixed_floor),
                      ple=dict(shards=ple_names, resident_bytes=0, params=ple_params))
    refusal = mtp_head_error(config, mapped) if available_heads(config)[1] else None
    if refusal and "mtp" in residency:
        raise ValueError(refusal)
    if "lm_head.weight" in shared:
        require(shared["lm_head.weight"][0]["dtype"] in {"BF16", "F16", "F32"},
                "passthrough lm_head.weight needs floating-point weights")
    for key in HEADS:
        name = f"{key}-00001.safetensors"
        present = name in shards
        headers = {tensor: row for tensor, (row, _) in groups[name].items()}
        measured = residency.get(key)
        enabled = present and not (key == "mtp" and refusal)
        require(bool(measured) == enabled, f"{key} resident receipt and supported shard roster disagree")
        expected = {tensor: size for tensor, size in plan["fixed_source_bytes"].items()
                    if optional_component(tensor) == key}
        require(expected == {tensor: end - begin for tensor, (_, (_, begin, end)) in groups[name].items()},
                f"{key} export differs from the source passthrough payload")
        if measured:
            require(measured["bytes"] >= recipe[name]["payload_bytes"] > 0,
                    f"{key} resident receipt is below its passthrough payload")
        params = plan["optional_params"][key] if "optional_params" in plan else sum(
            checkpoint_parameter_counts(headers).values())
        require(bool(params) == present, f"{key} parameter count and shard roster disagree")
        components[key] = dict(shards=[name] if present else [], params=params,
                               resident_bytes=measured["bytes"] if measured else 0)
        if measured:
            components[key]["resident_receipt_sha256"] = measured["sha256"]
    components["mtp"]["refusal"] = refusal
    components["base"]["params"] = plan["total_unique_params"] - sum(
        components[key]["params"] for key in ("ple", *HEADS))
    require(tuple(bool(components[key]["shards"]) for key in HEADS) == available_heads(config),
            "optional shard inventory disagrees with the source config")
    duplicate = 0
    if "mtp" in residency:
        vocab = [(rows, cols, (end - begin) // (rows * cols))
                 for key, (record, (_, begin, end)) in shared.items()
                 if key.endswith(".embed_tokens.weight") or key == head_tensor
                 for rows, cols in [record["shape"]]]
        duplicate = sum(vocab_parallel_rows(rows, 1) * cols * element_bytes for rows, cols, element_bytes in vocab)
    return shards, components, duplicate


def _validate_loader_assets(root, assets, config):
    def config_field(filename, field):
        require(filename in assets, f"missing required loader asset {filename}")
        doc = campaign_json((root / filename).read_bytes())
        require(isinstance(doc, dict) and isinstance(doc.get(field), str) and doc[field].strip(),
                f"invalid {field} in {filename}")
        return doc[field]

    tokenizer_class = config_field("tokenizer_config.json", "tokenizer_class")
    if "tokenizer.json" in assets:
        from tokenizers import Tokenizer

        try:
            tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        except Exception as exc:
            raise ValueError(f"invalid tokenizer.json: {exc}") from exc
        require(tokenizer.get_vocab_size() > 0, "empty tokenizer.json vocabulary")
    if tokenizer_class == "Qwen4Tokenizer":
        require({"tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py"} <= assets.keys(),
                "missing required Qwen4 tokenizer assets")
        seen = set()
        with (root / "tiktoken.model").open("rb") as file:
            for rank, line in enumerate(file):
                token, ordinal = line.split()
                token = b64decode(token, validate=True)
                require(token and token not in seen and int(ordinal) == rank, "invalid tiktoken.model vocabulary")
                seen.add(token)
        require(all(bytes([i]) in seen for i in range(256)), "incomplete tiktoken.model byte vocabulary")
    else:
        require("tokenizer.json" in assets, "missing required loader asset tokenizer.json")
    if available_heads(config)[0]:
        config_field("preprocessor_config.json", "image_processor_type")
        if set(config["architectures"]) & QWEN_VL:
            processor_class = config_field("processor_config.json", "processor_class")
            config_field("video_preprocessor_config.json", "video_processor_type")
            if processor_class == "Qwen4VLProcessor":
                require({"processing_qwen4.py", "encoding_qwen4.py"} <= assets.keys(),
                        "missing required Qwen4 processor assets")


def _publish_revisions(output, catalog_root, catalog, recipe, choices, readme):
    upload, loaders = {}, {}
    shared = catalog.shards | catalog.table["assets"]
    for name in (INDEX, SENSITIVITY, SERVING):
        path = catalog_root / name
        path.chmod(0o444)
        shared[name] = dict(bytes=path.stat().st_size, sha256=file_sha256hex(path))
    for name, choice in sorted(choices.items()):
        root = output / name
        root.mkdir()
        key = choice.shards, choice.vision, choice.mtp
        if key in loaders:
            source, generated = loaders[key]
            for filename in LOADER_FILES:
                (root / filename).hardlink_to(source / filename)
        else:
            catalog.write_checkpoint(choice, recipe, root)
            generated = {}
            for filename in LOADER_FILES:
                path = root / filename
                path.chmod(0o444)
                generated[filename] = dict(bytes=path.stat().st_size, sha256=file_sha256hex(path))
            loaders[key] = root, generated
        files = catalog.selected_files(choice)
        if name == "main":
            readme_ref = write(root, REVISION_README, readme)
            files.update({key: shared[key] for key in (INDEX, SENSITIVITY)})
            files[readme_ref["path"]] = dict(bytes=readme_ref["byte_count"], sha256=readme_ref["sha256"])
        for filename in files.keys() - {REVISION_README}:
            path = root / filename
            path.parent.mkdir(exist_ok=True)
            path.hardlink_to(catalog_root / filename)
        upload[name] = files | generated
    upload["catalog"] = shared
    write(output, UPLOAD_PLAN, codec.encoded(dict(schema=f"{SCHEMA}.upload.v1", revisions=upload)))
    verify_revision_trees(output)


def package_campaign(spec, base, output):
    """Stage the full catalog and exact loader files for each published revision."""
    required_assets = {"tokenizer_config.json", *spec.get("required_loader_assets", [])}
    require(required_assets <= spec["assets"].keys(), "missing required loader assets")
    priced, variants, menus, provenance, topology = _campaign_prices(spec, base)
    inputs = priced["inputs"]
    inputs_root = Path(priced["input_directory"])
    plan = read_pin(inputs_root, inputs["plan_inputs"])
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

    require(topology["fixed_wire_manifest"].keys() == priced["fixed_frames"].keys(),
            "fixed frame roster differs from topology")
    expected = {(module, fmt): (_head_filename(fmt) if owner(module) == "lm-head" else
                                f"block-{i:03d}-{j:02d}.safetensors")
                for i, module in enumerate(members) for j, fmt in enumerate(sorted(full[module]))}
    fixed = {(module, fmt): (_head_filename(fmt) if owner(module) == "lm-head" else
                            f"fixed-{i:03d}.safetensors")
             for i, (module, fmt) in enumerate(sorted(topology["fixed_wire_manifest"].items()))}
    require(len(set((expected | fixed).values())) == len(expected) + len(fixed), "shard filename collision")
    blocks = {module: {fmt: [expected[module, fmt], wire, resident, int(loss * scale)]
                       for fmt, (wire, resident, loss) in sorted(full[module].items())}
              for module in members}
    width = max(1, (max(map(len, blocks.values())) - 1).bit_length())
    frontiers = {edition: _project_frontier(frontier, members, blocks, menus[edition], scale,
                                           sum(priced["fixed_frames"].values()), width)
                 for edition, (_, _, frontier, _) in variants.items()}
    fixed_floor, = variants["blackwell"][1]["fixed_resident"]
    require([fixed_floor] == variants["universal"][1]["fixed_resident"], "fixed resident floors differ")
    recipe = {}
    residency = _optional_residency(spec, base, priced, variants)
    shards, components, config, quant, manifest, mtp_duplicate = _arm_variants(
        spec, base, catalog_root, recipe, priced, plan, topology, expected | fixed, fixed, fixed_floor, residency)
    require(plan["quantizable_params"] == priced["quantizable_params"]
            and config["architectures"] == plan["architectures"], "export and price population differ from the plan")
    text_args = required_engine_args(config, False)
    assets = {}
    for name, ref in spec["assets"].items():
        require(FILE.fullmatch(name) and name not in {CONFIG, WEIGHT_INDEX, MANIFEST, SENSITIVITY, REVISION_README, *shards}
                and not name.endswith(".safetensors"), "invalid loader asset name")
        source = pin(base, ref)
        assets[name] = freeze_file(source.path, catalog_root / name, source.sha256, ref.get("byte_count"))
    _validate_loader_assets(catalog_root, assets, config)
    sensitivity = codec.encoded(dict(schema=f"{SCHEMA}.sensitivity.v1", loss_scale=scale, choice_width=width,
                                     **encode_block_menus(blocks, shards), shards=shards,
                                     frontiers=frontiers, components=components, assets=assets,
                                     quantizable_params=priced["quantizable_params"], total_unique_params=plan["total_unique_params"]))
    sref = write(catalog_root, SENSITIVITY, sensitivity)
    serving = dict(schema=f"{SCHEMA}.serving.v1", config=config, quantization=quant, manifest=manifest, shards=recipe,
                   mtp_duplicate_bytes=mtp_duplicate)
    mref = write(catalog_root, SERVING, codec.encoded(serving))
    index = dict(schema=f"{SCHEMA}.index.v1", catalog_revision="catalog", sensitivity_sha256=sref["sha256"],
                 serving_sha256=mref["sha256"], stage0_2=provenance, text_only_engine_args=text_args, tiers={})
    catalog = CheckpointCatalog(codec.encoded(index), sensitivity)
    choices = {}
    epsilon = Fraction(str(spec.get("epsilon", "0.0005")))
    for edition in EDITIONS:
        for vision in (False, True) if components["vision"]["shards"] else (False,):
            for mtp in (False, True) if "mtp" in residency else (False,):
                for label, (choice, card) in tier_grid(catalog, edition, vision=vision, mtp=mtp, epsilon=epsilon).items():
                    prefix = "" if card and edition == "blackwell" else f"{edition}-"
                    name = campaign_label(prefix + label + ("-vl" if vision else "") + ("-mtp" if mtp else ""))
                    require(name not in choices and name not in {"main", "catalog"}, f"tier name collision at {name}")
                    choices[name] = choice
                    info = catalog.describe(choice, card_bytes=card)
                    del info["shards"]
                    del info["resident_params"]
                    info["native_revision"] = None if choice.required_engine_args else name
                    index["tiers"][name] = info
    flagship = campaign_label(spec["flagship"])
    if flagship.endswith("-mtp") and (refusal := components["mtp"]["refusal"]):
        raise ValueError(refusal)
    require(flagship in choices, "flagship must name a catalog tier")
    require(not choices[flagship].required_engine_args, "flagship must load with zero engine arguments")
    index["flagship"] = flagship
    readme = (f"# Tessera checkpoint\n\nThe default revision is `{flagship}`. "
              "Pass a tier's `native_revision` from `manifests/index.json` to `--revision`. "
              "Use the catalog selector to materialize tiers with `native_revision: null`. "
              "Give `--acknowledge-engine-args` when you materialize these tiers. "
              "Pass their `required_engine_args` to vLLM.\n")
    if text_args:
        readme += "\nQwen4 text-only tiers require `--language-model-only`. Tiers with `-vl` include vision weights.\n"
    if "mtp" in residency:
        readme += "\nMTP tiers require `--speculative-config` in the serving command.\n"
    elif refusal := components["mtp"]["refusal"]:
        readme += f"\n{refusal}\n"
    write(catalog_root, INDEX, codec.encoded(index))
    catalog = CheckpointCatalog(codec.encoded(index), sensitivity)
    native = {name: choice for name, choice in choices.items() if not choice.required_engine_args}
    _publish_revisions(output, catalog_root, catalog, serving, native | {"main": choices[flagship]}, readme.encode())
