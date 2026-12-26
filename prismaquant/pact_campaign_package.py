"""Package replayed PACT campaigns into a catalog and native Hugging Face revisions."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from . import io_rs
from .activation_operators import candidate_scale_group_k
from .ngram_source import table_tensors, validate_table_headers
from .companion_ple import require_universal_ple, write_into as write_companion_ple
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .file_identity import file_stat_signature
from .pact_campaign_io import campaign_label, catalog_roles, loader_inventory, pin, pinned_bytes, priced_serving_image, read_pin, require_export_image, role_digest, write
from .pact_campaign_report import (
    _campaign_prices, _catalog_curves, _catalog_parallelism, _catalog_source, _edition_prices as _edition_prices, _frontier_pairs,
    _measured_embedding_resident_bytes, _optional_residency, _packaged_curves, _release_rows, _resident_backings,
)
from .pact_campaign_roles import (
    block_format_key, mixed_representative, optional_component, qwen4_mtp_shares_vocab, tessera_supports_embed_placement,
    WINDOW_POLICY_KEYS, tessera_supports_mcw1_embedding, validate_serving_targets,
)
from .pact_checkpoint_catalog import (
    CONFIG, HEADS, INDEX, INDEX_SCHEMA, LICENSE_FILE, LOADER_FILES, MANIFEST, REVISION_README, SCHEMA,
    SENSITIVITY, SENSITIVITY_SCHEMA, SERVING,
    SHIPCARD, UPLOAD_PLAN, WEIGHT_CONTENT, WEIGHT_INDEX, apply_peak_memory, default_enforce_eager,
    engine_options, launch_args, load_memory_receipts, merge_engine_options, option_args, serving_launch,
    CheckpointCatalog, available_heads, encode_block_menus, encode_choices, flat_filename, mtp_head_error,
    catalog_tiers, publication_fields, require, required_engine_args, revision_shipcard, verify_revision_trees,
)
from .pact_checkpoint_reuse import revision_reuse
from .pact_embedding import (
    HOST_BF16_FORMAT, RAW_EMBEDDING_FORMATS, encoded_rank_bytes, host_pinned_record, is_mcw1_format, lookup_bytes,
    module_carry_bytes, world_shards,
)
from .pact_checkpoint_files import (
    audit_wires, bind_stored_blob, checked_tensor_header, frame_identity, frame_module_identity, frame_price_identity, freeze_file,
    operative_frame_scales, require_fixed_source_bytes, require_fixed_source_identity, require_sidecar_frames, tensor_parts,
    TableUse, alphabet_inventory, authenticated_tables, require_priced_alphabets, require_used_tables, verified_module_tensors,
)

def _check_fixed_embedding_floor(plan, emb, priced, floors):
    from .pact_embedding import world_shards

    tp = plan["tensor_parallel"]
    world = tp * (plan.get("expert_parallel", 1) if plan.get("stacks") else 1)
    tp_emb = emb["resident_bytes_by_rank"]
    if is_mcw1_format(emb["format"]):  # the census holds the carries that Stage 1 encoded
        tp_emb = encoded_rank_bytes(emb, emb["format"], priced["frames"][f"{emb['format']}/{emb['owner']}"].get(
            "carry_blob_bytes_by_rank"))
    require(isinstance(tp_emb, list) and len(tp_emb) == tp,
            f"Stage 2 fixed floor embedding resident bytes differ from EmbeddingShard {tp_emb}")
    expected_emb = list(world_shards(tp_emb, world))
    measured_emb = _measured_embedding_resident_bytes(priced, emb["runtime_module"])
    require(measured_emb == expected_emb and len(floors) == world
            and all(f >= e for f, e in zip(floors, expected_emb, strict=True)),
            f"Stage 2 fixed floor embedding resident bytes {measured_emb} differ from EmbeddingShard {expected_emb}")


def _head_filename(fmt):
    name = f"lm-head-{fmt.lower()}.safetensors"
    require(flat_filename(name) and len(name) <= 255, f"invalid output head format {fmt}")
    return name


def _embed_filename(fmt):
    name = f"embed-tokens-{fmt.lower()}.safetensors"
    require(flat_filename(name) and len(name) <= 255, f"invalid embedding format {fmt}")
    return name


def _stable_shard(destination, parts):
    """Write a canonical safetensors header and stream the original tensor bytes.

    Returns ``(payload bytes, file record)``: the file's SHA-256 and size come
    from the bytes as they are written, so the shard is never read back.
    """
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (record, (_, begin, end)) in sorted(parts.items()):
        header[name] = dict(dtype=record["dtype"], shape=record["shape"],
                            data_offsets=[offset, offset + end - begin])
        offset += end - begin
    raw = codec.encoded(header)
    raw += b" " * (-len(raw) % 8)
    head = len(raw).to_bytes(8, "little") + raw
    spans = [parts[name][1] for name in sorted(parts)]
    io_rs.library()  # Resolve before creating the destination.
    with ExitStack() as stack:
        fds = {path: stack.enter_context(open(path, "rb")).fileno()
               for path in dict.fromkeys(path for path, _, _ in spans)}
        with destination.open("xb") as output:
            written = io_rs.write_concat(output.fileno(), head, [(fds[p], b, e) for p, b, e in spans])
    require(written is not None, f"short tensor read from one of {sorted(fds)}")
    sha256, size = written
    return offset, dict(sha256=sha256, bytes=size)


def _put_shard(root, recipe, name, parts, *, modules=None, groups=None, frozen=None, role_units=None):
    path = root / name
    if frozen is None:
        payload, frozen = _stable_shard(path, parts)
        path.chmod(0o444)
    else:
        payload = sum(end - begin for _, (_, begin, end) in parts.values())
    modules = modules or {}
    passthrough = payload - sum(module.get("checkpoint_tensor_bytes", module["container_bytes"])
                                for module in modules.values())
    require(passthrough >= 0, f"wire manifest exceeds shard payload at {name}")
    recipe[name] = dict(tensors=sorted(parts), payload_bytes=payload, passthrough_bytes=passthrough,
                        modules=modules, groups=groups or {})
    if role_units is not None:
        recipe[name]["role_units"] = role_units
    return frozen


def _put_shards(root, recipe, rows):
    """Write independent shards on the IO pool, then enter each one in the recipe on this thread, in row order.

    A row is ``(name, parts, keyword arguments of _put_shard)``. Each call fills a private recipe, so ``recipe`` has
    one writer and no entry after a failure. Return the file records by name.
    """
    from resource import RLIM_INFINITY, RLIMIT_NOFILE, getrlimit

    from .pact_campaign_offload import each_on_io_pool

    def put(row):
        name, parts, options = row
        entry = {}
        return entry, _put_shard(root, entry, name, parts, **options)

    # One call holds its output and each of its sources open. The calls together use half of the descriptors, and the
    # rest of the process keeps the other half.
    files, name = max(((1 + len({path for _, (path, _, _) in parts.values()}), name) for name, parts, _ in rows),
                      default=(1, None))
    soft = getrlimit(RLIMIT_NOFILE)[0]
    limit = None if soft == RLIM_INFINITY else soft // 2 // files
    require(limit != 0, f"{name} needs {files} open files, more than half of the descriptor limit {soft}: raise the limit")
    written = each_on_io_pool(put, rows, limit=limit,
                              weigh=lambda row: sum(end - begin for _, (_, begin, end) in row[1].values()))
    for entry, _ in written:
        recipe.update(entry)
    return {name: frozen for (name, _, _), (_, frozen) in zip(rows, written, strict=True)}


def _producer_evidence(doc, plan, topology, binding):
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
    from .pact_campaign_ranks import producer_fit

    fit = producer_fit(doc["totals"].get("per_rank"), plan, binding)
    parallel = _catalog_parallelism(plan, topology, fit)
    fitted = fit is not None or parallel != {"tp_size": 1}
    moe = doc["routed_moe"]
    return dict(source=doc["source"], git=doc["git"], serving_gate=gate, requires_lanes=lanes,
                routed_moe={key: moe[key] for key in ("reason", "packed_source_tensors", "unpacked_source_tensors", "modules")},
                **{k: doc[k] for k in WINDOW_POLICY_KEYS if k in doc},
                fp4_attested=doc["vllm_fp4_predicate"]["attested"], per_rank=fitted,
                **({"parallelism": parallel} if fitted else {}),
                pricing_backend=platform if is_rdna_pricing_backend(platform) else "cuda")


def _mtp_source_parts(spec, base, plan, scratch):
    """Copy the pinned MTP source shards once into package storage and return their MTP tensor parts."""
    from .pact_campaign_offload import read_mtp_source

    if (override := spec.get("mtp_source")) is None:
        return {}
    _, mapping, _ = read_mtp_source(plan, base, override, copy=scratch)
    return tensor_parts(scratch, mapping, {name for name in mapping if optional_component(name) == "mtp"}, {})


def _arm_variants(spec, base, root, recipe, priced, plan, topology, expected, pruned, fixed, extra_fixed, fixed_floor, residency,
                  fixed_source, config, scratch, catalog, stored_blobs):
    from .pact_campaign_offload import each_on_io_pool, file_weight, passthrough_identity
    from .pact_campaign_plan import deployed, is_output_head, require_export_damping, require_export_window_source, require_tessera_plan

    require_tessera_plan(plan, "package_campaign")
    # _catalog_source verified each pinned MTP source shard; the copy passes the same file digests.
    mtp_parts = _mtp_source_parts(spec, base, plan, scratch)
    inputs = priced["inputs"]
    extra_blocks = {block for block, _ in extra_fixed}
    emb = plan.get("embedding", {})
    lookup = emb.get("owner") if "formats" in emb else None
    shards, components, quantization, manifest, arms = {}, None, None, None, []
    device_placement = False
    image = priced_serving_image(priced)  # the package holds exports for the image of the prices (#6184)
    for arm in sorted(spec["exports"], key=lambda item: item["binding"]["sha256"]):
        checkpoint = (base / arm["checkpoint"]).resolve(strict=True)
        binding = read_pin(base, arm["binding"])
        require(binding["plan_inputs_sha256"] == inputs["plan_inputs"]["sha256"]
                and binding["source_files_sha256"] == catalog["source_files"]["sha256"], "export source differs from wire catalog")
        doc = read_pin(checkpoint, dict(path=MANIFEST, sha256=binding["manifest_sha256"]))
        require_export_image(binding, plan, image, doc)
        require_export_damping(plan, doc, spec)
        require_export_window_source(plan, doc, spec)
        current = read_pin(checkpoint, dict(path=CONFIG, sha256=binding["config_sha256"]))
        quant = current.pop("quantization_config")
        require(codec.encoded(config) == codec.encoded(current), "export changed the source configuration")
        deployed_modules, served = deployed(plan, topology, doc, config=config, files=binding["files"], require_digests=True,
                                            unified_memory=priced.get("unified_memory"))
        validate_serving_targets(quant, doc["modules"], architectures=config.get("architectures"))
        groups = quant.pop("config_groups")
        quant.pop("quant_method")
        placement = quant.pop("embed_placement", None)  # Each arm places its own lookup (Tessera C10).
        raw = served.get(lookup)
        require(placement == {lookup: "host_pinned"} if raw == HOST_BF16_FORMAT else
                placement in (None, {lookup: "device"}) if raw == "BF16" else placement is None,
                "export embedding placement differs from its assignment")
        if placement is not None:
            require(tessera_supports_embed_placement(),
                    "the pinned Tessera cannot serve a declared embed_tokens placement (Tessera C10)")
            device_placement = device_placement or placement == {lookup: "device"}
        if lookup and lookup not in deployed_modules:
            require(lookup in quant["ignore"], "missing raw embedding ignore target")
            quant["ignore"].remove(lookup)
        common = _producer_evidence(doc, plan, topology, binding)
        require(quantization in (None, quant) and manifest in (None, common),
                "export quantization or serving admission differs across arms")
        quantization, manifest = quant, common
        for block, info in deployed_modules.items():
            fmt = block_format_key(info["role_formats"])
            if block == emb.get("owner"):
                # An MCW1 kind 1 export holds the carries that Stage 1 encoded and Stage 2 priced, to 0 B.
                carry = module_carry_bytes(info)
                ranks = encoded_rank_bytes(emb, fmt, carry)
                whole, = lookup_bytes(fmt, emb["shape"], 1, carry_blob_bytes_by_rank=carry and [sum(carry)])
                price = priced["frames"].get(f"{fmt}/{block}", {})
                require(info.get("resident_bytes_by_rank") == ranks and info.get("resident_bytes_resident_mode") == whole
                        and (not is_mcw1_format(fmt) or carry == price.get("carry_blob_bytes_by_rank"))
                        and ("lookup_resident" not in price
                             or list(world_shards(ranks, len(price["lookup_resident"]))) == price["lookup_resident"]),
                        f"export embedding resident bytes differ from plan at {block}/{fmt}")
                continue
            if block in extra_blocks:
                continue
            price = priced["frames"][f"{fmt}/{block}"]
            expected_frame = priced["fixed_frames"].get(block, price["container_bytes"])
            require(info["container_bytes"] == expected_frame, f"export uses a different frame at {block}/{fmt}")
            require(codec.encoded(frame_identity(info, operative_frame_scales(block, info), modeled="reference_operators" in price)) ==
                    codec.encoded(frame_price_identity(price)),
                    f"export frame identity differs from prices at {block}/{fmt}")
            for unit, role in zip(info["member_order"], info["source_roles"], strict=True):
                role_format = info["role_formats"][unit]
                wires = catalog_roles(catalog["catalog"], role_format, unit)
                require(role["cached_blob_sha256"] == role_digest([row["blob_sha256"] for row in wires]),
                        f"export used different cached wires at {unit}/{role_format}")
                for row in wires:
                    bind_stored_blob(stored_blobs, row)
        arms.append((checkpoint, binding, doc, groups, deployed_modules))
    embed_shards = {shard for (block, _), shard in extra_fixed.items() if optional_component(block, config) != "mtp"}
    mtp_wire_shards = {shard for (block, _), shard in extra_fixed.items() if optional_component(block, config) == "mtp"}
    pool, refs = {}, {}
    for checkpoint, binding, doc, groups, deployed_modules in arms:
        with TemporaryDirectory(prefix=".arm-", dir=root) as scratch:
            frozen = Path(scratch)
            require(all(flat_filename(name) and name.endswith(".safetensors") for name in binding["files"]),
                    "invalid export shard name")
            # Each copy hashes in Rust without the GIL; every copy ends before the first failure is raised.
            each_on_io_pool(lambda row: freeze_file(checkpoint / row[0], frozen / row[0], row[1]), binding["files"].items(),
                            weigh=lambda row: file_weight(checkpoint / row[0]))
            if digest := binding["body_index_sha256"]:
                (frozen / WEIGHT_INDEX).write_bytes(pinned_bytes(checkpoint, dict(path=WEIGHT_INDEX, sha256=digest)))
            tables = authenticated_tables(checkpoint, doc, binding=binding, freeze=frozen)
            arm_refs = {}
            mapped = loader_inventory(frozen)
            require(mapped == binding["tensors"], "frozen arm tensor roster differs from export binding")
            # As in Stage 4, each sidecar's roles and frozen wire bytes must be the Stage 2 price: a CPU and a
            # CUDA export of one campaign cannot both pass unless they wrote the same bytes.
            if sidecars := {block: info for block, info in deployed_modules.items() if block in extra_blocks or block == lookup}:
                require_sidecar_frames(priced, sidecars, audit_wires(frozen, sidecars, complete=False, tables=tables))
            remainder, headers = set(mapped), {}
            pending = {}
            for block, info in deployed_modules.items():
                native = info["source_module"]
                original = doc["modules"][native]
                fmt = block_format_key(info["role_formats"])
                (group, scheme), = ((key, row) for key, row in groups.items() if row["targets"] == [native])
                use = TableUse(tables)
                parts = verified_module_tensors(native, original, scheme, frozen, mapped, remainder, headers,
                                                head=is_output_head(info, plan), tables=use,
                                                stored_blobs=stored_blobs if tables else None,
                                                stored=priced.get("stored_frames", {}).get(f"{info['format']}/{block}"))
                if use.used:
                    arm_refs[block] = sorted(use.used)
                remainder.difference_update(parts)
                if (block, fmt) in pruned:
                    continue
                name = expected[block, fmt]
                if use.used:
                    require(refs.setdefault(name, arm_refs[block]) == arm_refs[block], "shared tables differ across arms")
                    pool.update({k: tables[k] for k in use.used})
                if name not in shards:
                    role_units = None
                    if len(set(info["role_formats"].values())) > 1:
                        role_units = {role["tensor"]: unit for unit, role in
                                      zip(info["member_order"], info["source_roles"], strict=True)}
                    runtime = (plan["embedding"]["runtime_module"] if plan.get("embedding") and block == plan["embedding"]["owner"]
                               else plan["mtp_plan"]["runtime_modules"][block] if plan.get("mtp_plan") and block in plan["mtp_plan"]["runtime_modules"]
                               else plan["runtime_modules"][block])
                    pending[name] = (parts, {native: original}, {group: scheme}, role_units, runtime, info["role_formats"])
            require_used_tables(tables, arm_refs)
            require_priced_alphabets(priced, deployed_modules, doc, refs=arm_refs)
            require(all(not name.endswith((".wire", ".wire_bytes", ".input_global_scale", ".trellis_input_global_scale"))
                        for name in remainder), "unowned wire or scale in export")
            if lookup and lookup not in deployed_modules:
                tensor = emb["tensor"]
                require(tensor in remainder and fixed_source["lookup_source"] == passthrough_identity(frozen, mapped, [tensor])[tensor],
                        "raw embedding differs from source")
                remainder.remove(tensor)
                # Both raw lookups package the same verified source bytes.
                for name in filter(None, (expected.get((lookup, fmt)) for fmt in RAW_EMBEDDING_FORMATS)):
                    if name not in shards:
                        pending[name] = (tensor_parts(frozen, mapped, [tensor], headers), {}, {}, None, emb["runtime_module"], None)
            swapped = remainder & mtp_parts.keys()
            parts = tensor_parts(frozen, mapped, remainder - swapped, headers) | {name: mtp_parts[name] for name in swapped}
            expected_body = fixed_source["bytes"].keys() - fixed_source["ple_weight_map"].keys()
            require_fixed_source_bytes({name: fixed_source["bytes"][name] for name in expected_body},
                                       {name: end - begin for name, (_, (_, begin, end)) in parts.items()})
            require_fixed_source_identity(fixed_source["tensors"], passthrough_identity(frozen, mapped, remainder - swapped))
            shards |= _put_shards(root, recipe, [
                (name, parts_i, dict(modules=modules, groups=schemes, role_units=role_units))
                for name, (parts_i, modules, schemes, role_units, _, _) in pending.items()])
            for name, (_, modules, _, role_units, runtime, formats) in pending.items():
                if role_units and any(map(candidate_scale_group_k, formats.values())):
                    recipe[name]["role_formats"] = formats
                if runtime not in modules:
                    recipe[name]["runtime_module"] = runtime
                if lookup and name == expected.get((lookup, HOST_BF16_FORMAT)):
                    recipe[name]["host_pinned"] = host_pinned_record(emb["tensor"], emb["shape"], plan["tensor_parallel"])
                elif lookup and name == expected.get((lookup, "BF16")) and (device_placement or priced.get("unified_memory") is False):
                    recipe[name]["embed_placement"] = "device"
            if components is None:
                payloads, components, mtp_duplicate = _components(
                    fixed_floor, root, recipe, plan, parts, mapped, set(fixed.values()) | embed_shards,
                    mtp_wire_shards, config, residency, fixed_source["tensors"])
    require(shards.keys() == set(expected.values()), "exports do not cover the complete wire inventory")
    return shards | payloads, components, quantization, manifest, mtp_duplicate, alphabet_inventory(pool, refs)


def _link_table(source, target, ref):
    """Use a private copy-on-write clone, or link an immutable local shard."""
    import errno
    import fcntl
    import os
    import stat

    info = source.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_size == ref.get("bytes", info.st_size),
            f"invalid offload file at {source}")
    signature = file_stat_signature(info)[:4]
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    with os.fdopen(fd, "rb") as src, ExitStack() as cleanup:
        require(file_stat_signature(os.fstat(fd))[:4] == signature, f"offload shard changed while opening {source.name}")
        with target.open("xb") as dst:
            cleanup.callback(target.unlink, missing_ok=True)
            try:
                fcntl.ioctl(dst, 0x40049409, src.fileno())  # FICLONE
            except OSError as exc:
                if exc.errno not in (errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL, errno.ENOSYS):
                    raise
                require(not info.st_mode & 0o222, "offload shard must be read-only when file cloning is unavailable")
                target.unlink()
                cleanup.pop_all()
                target.hardlink_to(source)
                cleanup.callback(target.unlink, missing_ok=True)
                linked = target.lstat()
                require(file_stat_signature(linked)[:4] == signature and linked.st_mode == info.st_mode,
                        f"offload shard changed while linking {source.name}")
            else:
                require(target.lstat().st_size == info.st_size, f"invalid cloned size for {source.name}")
                os.fchmod(dst.fileno(), 0o444)
        require(file_sha256hex(target) == ref["sha256"], f"file identity differs for {source.name}")
        cleanup.pop_all()
    return dict(bytes=info.st_size, sha256=ref["sha256"])


def _components(fixed_floor, root, recipe, plan, shared, mapped, fixed, mtp_wire_shards, config, residency, identities):
    from tessera.grammar import vocab_parallel_rows

    from .pact_campaign_plan import checkpoint_parameter_counts, output_head_tensor

    groups = defaultdict(dict)
    head_tensor = output_head_tensor(plan) or "lm_head.weight"
    ple = plan["shared_files"]
    ple_map = ple.get("weight_map", {})
    expected = plan["fixed_source_bytes"]
    patterns = plan.get("file_backed_tables")
    require(ple_map.keys() <= expected.keys(), "host PLE roster differs from the source plan")
    if ple:
        require(table_tensors(expected, patterns).keys() == ple_map.keys(), "offload shard contains a non-PLE tensor")
    elif patterns:
        require(not table_tensors(expected, patterns, required=False), "missing file-backed table shards")
    require(not table_tensors(shared, patterns, required=False), "host PLE leaked into the body export")
    for name, row in shared.items():
        component = optional_component(name, config)
        filename = (f"{component}-00001.safetensors" if component else
                    "lm-head-bf16.safetensors" if name == head_tensor else "base-fixed.safetensors")
        groups[filename][name] = row
    require("base-fixed.safetensors" in groups, "missing fixed base tensors")
    shards = _put_shards(root, recipe, [(name, parts, {}) for name, parts in groups.items()])
    ple_names, ple_headers = [], {}
    by_file = defaultdict(set)
    if ple:
        from .pact_campaign_offload import each_on_io_pool, file_weight

        for name, shard in ple_map.items():
            by_file[shard].add(name)
        require(by_file.keys() == ple["files"].keys(), "host PLE shard inventory differs")
        records = {}

        def stage_table(name):
            require(flat_filename(name) and name.endswith(".safetensors") and name not in shards,
                    "invalid or conflicting PLE shard name")
            ref = ple["files"][name]
            source = Path(ref["source"])
            records[name] = (_link_table(source, root / name, ref) if patterns else
                             freeze_file(source, root / name, ref["sha256"], ref.get("bytes")))

        each_on_io_pool(stage_table, sorted(by_file), weigh=lambda name: file_weight(ple["files"][name].get("source", "")))
        for name, record in sorted(records.items()):
            frozen = root / name
            names = by_file[name]
            checked = checked_tensor_header(str(frozen))
            headers = {key: row for key, row in checked[0].items() if key != "__metadata__"}
            require(headers.keys() == names, f"host PLE shard roster differs at {name}")
            source_dtypes = {key: identities[key][0] for key in names} if patterns else None
            require_universal_ple(headers, f" at {name}", source_dtypes=source_dtypes)
            require(all(headers[key]["shape"] == identities[key][1] for key in names),
                    f"offloaded table shape differs at {name}")
            ple_headers.update(headers)
            parts = tensor_parts(root, dict.fromkeys(names, name), names, {str(frozen): checked})
            require_fixed_source_bytes({tensor: expected[tensor] for tensor in names},
                                       {tensor: end - begin for tensor, (_, (_, begin, end)) in parts.items()})
            shards[name] = _put_shard(root, recipe, name, parts, frozen=record)
            ple_names.append(name)
    if patterns:
        validate_table_headers(ple_headers, offload=True)
    ple_params = sum(checkpoint_parameter_counts({k: v for k, v in ple_headers.items() if not k.endswith(".scale")}).values())
    components = dict(base=dict(shards=sorted(fixed | {name for name in groups if name.startswith(("base-", "lm-head-"))}),
                                resident_bytes=fixed_floor),
                      ple=dict(shards=ple_names, resident_bytes=0, params=ple_params))
    if any(row["dtype"] != "BF16" for row in ple_headers.values()):
        components["ple"]["payload_bytes"] = sum(recipe[name]["payload_bytes"] for name in ple_names)
    has_mtp = available_heads(config)[1]
    shared_vocab = has_mtp and qwen4_mtp_shares_vocab(config)
    refusal = mtp_head_error(config, mapped) if has_mtp else None
    if refusal and "mtp" in residency:
        raise ValueError(refusal)
    if "lm_head.weight" in shared:
        require(shared["lm_head.weight"][0]["dtype"] in {"BF16", "F16", "F32"},
                "passthrough lm_head.weight needs floating-point weights")
    for key in HEADS:
        name = f"{key}-00001.safetensors"
        component_shards = sorted(([name] if name in shards else []) + (sorted(mtp_wire_shards) if key == "mtp" else []))
        present = bool(component_shards)
        headers = {tensor: row for tensor, (row, _) in groups[name].items()}
        measured = residency.get(key)
        enabled = present and not (key == "mtp" and refusal)
        require(bool(measured) == enabled, f"{key} resident receipt and supported shard roster disagree")
        if measured:
            payload_total = sum(recipe[s]["payload_bytes"] for s in component_shards)
            require(measured["bytes"] >= payload_total > 0,
                    f"{key} resident receipt is below its passthrough payload")
        params = plan["optional_params"][key] if "optional_params" in plan else sum(
            checkpoint_parameter_counts(headers).values())
        require(bool(params) == present, f"{key} parameter count and shard roster disagree")
        components[key] = dict(shards=component_shards, params=params,
                               resident_bytes=measured["bytes"] if enabled else None if present else 0)
        if measured:
            components[key]["resident_receipt_sha256"] = measured["sha256"]
    components["mtp"]["refusal"] = refusal
    if shared_vocab and not refusal:
        components["mtp"]["shared_vocab"] = True
    components["base"]["params"] = plan["total_unique_params"] - sum(
        components[key]["params"] for key in ("ple", *HEADS))
    require(tuple(bool(components[key]["shards"]) for key in HEADS) == available_heads(config),
            "optional shard inventory disagrees with the source config")
    duplicate = 0
    if "mtp" in residency and not shared_vocab:
        vocab = [(rows, cols, (end - begin) // (rows * cols))
                 for key, (record, (_, begin, end)) in shared.items()
                 if key.endswith(".embed_tokens.weight") or key == head_tensor
                 for rows, cols in [record["shape"]]]
        duplicate = sum(vocab_parallel_rows(rows, 1) * cols * element_bytes for rows, cols, element_bytes in vocab)
    return shards, components, duplicate


def _revision_histogram(recipe, choice, shipcard):
    from tessera.metadata import module_activation_contract

    statuses, operators = Counter(), Counter()
    for shard in choice.shards:
        for name, module in recipe["shards"][shard]["modules"].items():
            units = len(module["roles"])
            statuses[module.get("route_status") or "unattested"] += units
            if module.get("structure") != "embedding_gather":
                operators[module_activation_contract(module["family"], module, name)] += units
    return shipcard.route_histogram_claim(dict(units_total=statuses.total(), route_status_counts=statuses,
                                               activation_contracts=operators))


def _publish_revisions(output, catalog_root, catalog, recipe, choices, companion, base, cards, shipcard):
    require(cards.keys() <= choices.keys() and (not cards or "repo_id" in catalog.index),
            "shipcards require a repo_id and published model revisions")
    upload, loaders = {}, {}
    shared = catalog.shards | catalog.table["assets"]
    for name in (INDEX, SENSITIVITY, SERVING, *companion):
        path = catalog_root / name
        path.chmod(0o444)
        shared[name] = dict(bytes=path.stat().st_size, sha256=file_sha256hex(path))
    for name, choice in sorted(choices.items()):
        root = output / name
        root.mkdir()
        key = choice.shards, choice.vision, choice.mtp
        if key in loaders:
            source, generated = loaders[key]
            for filename in generated:
                (root / filename).hardlink_to(source / filename)
        else:
            generated = {}
            for filename in catalog.write_checkpoint(choice, recipe, root):
                path = root / filename
                path.chmod(0o444)
                generated[filename] = dict(bytes=path.stat().st_size, sha256=file_sha256hex(path))
            loaders[key] = root, generated
        files = catalog.selected_files(choice)
        if name == "main":
            files.update({key: shared[key] for key in (INDEX, SENSITIVITY)})
        for filename in files:
            path = root / filename
            path.parent.mkdir(exist_ok=True)
            path.hardlink_to(catalog_root / filename)
        upload[name] = files | generated
        for filename, raw in catalog.revision_metadata(name, choice).items():
            ref = write(root, filename, raw)
            upload[name][filename] = dict(bytes=len(raw), sha256=ref["sha256"])
    if "repo_id" in catalog.index:
        # Finish all hard links first. Each link changes the shared weight's ctime.
        for name, files in upload.items():
            root = output / name
            path = root / SHIPCARD
            if name in cards:
                raw = pinned_bytes(base, cards[name])
                card = revision_shipcard(raw, root, shipcard)
                write(root, SHIPCARD, raw)
                if evidence := shipcard.card_route_census_evidence(card):
                    source = (base / cards[name]["path"]).with_name(evidence)
                    files[evidence] = freeze_file(source, root / evidence, card["slots"]["route.census"]["census_evidence_sha256"])
                problems = shipcard.verify(card, model_dir=root)
                require(problems == [], f"unverified shipcard in revision {name}: {problems}")
            else:
                build = dict(revision=name, files_sha256=codec.sha256(files),
                             route_histogram=_revision_histogram(recipe, choices[name], shipcard))
                card = shipcard.build_shipcard(root, lane="tessera", build=build,
                                               attested_weight_stats=shipcard.weight_stat_attestation(root))
                card["model_dir"] = name
                shipcard.write_shipcard(path, card)
            files[SHIPCARD] = dict(bytes=path.stat().st_size, sha256=file_sha256hex(path))
    upload["catalog"] = shared
    reuse = revision_reuse(upload, recipe["shards"], catalog.index.get("release_ladders", {}))
    write(output, UPLOAD_PLAN, codec.encoded(dict(schema=f"{SCHEMA}.upload.v1", revisions=upload, reuse=reuse)))


def package_campaign(spec, base, output, *, shipcard=None):
    """Stage the frontier catalog and exact loader files for each published revision."""
    from .pact_campaign_plan import block_owners, output_head_tensor, require_tessera_plan

    require("repo_id" not in spec or shipcard is not None, "use the campaign package command for Hub publication")
    required_assets = {"tokenizer_config.json", *spec.get("required_loader_assets", [])}
    require(required_assets <= spec["assets"].keys(), "missing required loader assets")
    priced, variants, menus, provenance, topology = _campaign_prices(spec, base)
    plan, config, fixed_source, producer = _catalog_source(spec, base, priced)
    if "campaign" in spec:
        pins = spec["campaign"]
        edition = spec["variants"][spec["variant"]]
        report = read_pin(base, pins["report"])
        require(edition["prices"] == pins["prices"] and edition["summary"] == pins["report"]
                and report["solved"]["sha256"] == pins["solved"]["sha256"]
                and all(variants[spec["variant"]][0]["inputs"][k] == pins[k]
                        for k in ("plan_inputs", "topology", "catalog"))
                and read_pin(base, pins["selection"])["selected"], "different campaign package inputs")
        pinned_bytes(base, pins["solved"])
    publication = publication_fields(spec, priced, plan, config)
    owners = block_owners(plan, topology, config=config)
    catalog_root = output / "catalog"
    catalog_root.mkdir()
    members = dict(sorted(priced["members"].items()))
    full = menus["blackwell"]
    scale, curves, vectors = _catalog_curves(priced, variants, menus)
    releases = _release_rows(variants, scale)
    used_pairs = _frontier_pairs(members, _packaged_curves(curves, releases))
    used_menus = {block: {fmt: row for fmt, row in menu.items() if (block, fmt) in used_pairs}
                  for block, menu in full.items()}
    pruned = {(block, fmt) for block, menu in full.items() for fmt in menu} - used_pairs
    mixed_formats = {key: mixed_representative(roles.values()) for menu in used_menus.values() for key, (_, _, _, roles) in menu.items()
                     if len(set(roles.values())) > 1}
    head = output_head_tensor(plan)
    def owner(module):
        units = members.get(module, plan["fixed_members"].get(module, ()))
        return "lm-head" if head and any(plan["source_keys"].get(unit) == head for unit in units) else module

    fixed_wires = {module: fmt for module, fmt in topology["fixed_wire_manifest"].items()
                   if fmt not in ("BF16", "PASSTHROUGH")}
    require(fixed_wires.keys() == priced["fixed_frames"].keys(),
            "fixed frame roster differs from topology")
    # Keep the original uniform shard numbers in native loader files.
    uniform = {block: sorted(fmt for fmt, (_, _, _, roles) in menu.items() if fmt in roles.values())
               for block, menu in full.items()}
    emb = plan.get("embedding", {})
    expected = {(module, fmt): (_embed_filename(fmt) if module == emb.get("owner") else
                                _head_filename(fmt) if owner(module) == "lm-head" else
                                f"block-{i:03d}-{j:02d}.safetensors")
                for i, module in enumerate(members) for j, fmt in enumerate(uniform[module]) if (module, fmt) in used_pairs}
    expected.update({(module, key): f"block-{codec.sha256([module, key])}.safetensors"
                     for module, menu in used_menus.items() for key in menu.keys() & mixed_formats.keys()})
    fixed = {(module, fmt): (_head_filename(fmt) if owner(module) == "lm-head" else
                            f"fixed-{i:03d}.safetensors")
             for i, (module, fmt) in enumerate(sorted(fixed_wires.items()))}
    extra_fixed = {}
    if "format" in emb:
        extra_fixed[emb["owner"], emb["format"]] = _embed_filename(emb["format"])
    if mtp_plan := plan.get("mtp_plan"):
        for i, (mod, fmt) in enumerate(sorted(mtp_plan["formats"].items())):
            extra_fixed[mod, fmt] = f"mtp-frame-{i:03d}.safetensors"
    all_fixed = fixed | extra_fixed
    require(len(set((expected | all_fixed).values())) == len(expected) + len(all_fixed), "shard filename collision")
    # Tessera d5fab080 has contract v89 but no C10, so it ignores explicit placement on host and device lookups.
    require((not any(fmt == HOST_BF16_FORMAT for _, fmt in expected)
             and not (priced.get("unified_memory") is False and any(fmt == "BF16" for _, fmt in expected)))
            or tessera_supports_embed_placement(),
            "the pinned Tessera cannot serve a declared embed_tokens placement (Tessera C10)")
    require(not any(is_mcw1_format(fmt) for _, fmt in (*expected, *extra_fixed)) or tessera_supports_mcw1_embedding(),
            "the pinned Tessera cannot serve an MCW1 embed_tokens body (Tessera C11)")
    blocks = {module: {fmt: [expected[module, fmt], wire, resident, int(loss * scale)]
                       for fmt, (wire, resident, loss, _) in sorted(used_menus[module].items())}
              for module in members}
    width = max(1, (max(map(len, blocks.values())) - 1).bit_length())
    indexes = [{fmt: i for i, fmt in enumerate(menu)} for menu in blocks.values()]
    def packed(row):
        resident, loss, formats = row
        return resident, loss, encode_choices([idx[f] for idx, f in zip(indexes, formats, strict=True)], width)
    frontiers = {edition: list(map(packed, rows)) for edition, rows in curves.items()}
    release_rows = {edition: {campaign_label(n): [cap, *packed(row)] for n, cap, row in rows}
                    for edition, rows in releases.items()}
    require(all(len(release_rows[e]) == len(rows) for e, rows in releases.items()), "duplicate release name")
    floors = variants["blackwell"][1]["fixed_resident"]
    fixed_floor = max(floors)
    require(all(floors == schedule["fixed_resident"] for _, schedule, _, _ in variants.values()),
            "fixed resident floors differ")
    if "format" in emb:
        _check_fixed_embedding_floor(plan, emb, priced, floors)
    recipe, stored_blobs = {}, {}
    residency = _optional_residency(spec, base, priced, variants)
    with TemporaryDirectory(prefix=".mtp-", dir=catalog_root) as scratch:
        shards, components, quant, manifest, mtp_duplicate, alphabets = _arm_variants(
            spec, base, catalog_root, recipe, priced, plan, topology, expected | all_fixed, pruned, fixed, extra_fixed,
            fixed_floor, residency, fixed_source, config, Path(scratch), producer, stored_blobs)
    del producer
    require(plan["quantizable_params"] == priced["quantizable_params"]
            and config["architectures"] == plan["architectures"], "export and price population differ from the plan")
    text_args = required_engine_args(config, False)
    common_args = launch_args(spec, config, components["ple"], manifest["pricing_backend"])
    require_tessera_plan(plan, "package_campaign")
    merged_options = merge_engine_options(plan["engine_options"], spec)
    options = engine_options(merged_options)
    serve_env, eager = serving_launch(spec, merged_options)
    assets = {}
    for name, ref in spec["assets"].items():
        require(flat_filename(name) and name not in {*LOADER_FILES, SENSITIVITY, REVISION_README, LICENSE_FILE,
                                                     SHIPCARD, WEIGHT_CONTENT, *shards}
                and not name.endswith(".safetensors"), "invalid loader asset name")
        source = pin(base, ref)
        assets[name] = freeze_file(source.path, catalog_root / name, source.sha256, ref.get("byte_count"))
    fixed_formats = {shard: fmt for (_, fmt), shard in all_fixed.items()}
    sensitivity = codec.encoded(dict(schema=SENSITIVITY_SCHEMA, loss_scale=scale, choice_width=width,
                                     **encode_block_menus(blocks, shards), shards=shards, **alphabets,
                                     mixed_formats=mixed_formats,
                                     fixed_formats=fixed_formats,
                                     frontiers=frontiers, components=components, assets=assets,
                                     **({"resident_by_rank": vectors} if vectors else {}),
                                     **({"release_rows": release_rows} if releases else {}),
                                     quantizable_params=priced["quantizable_params"], total_unique_params=plan["total_unique_params"]))
    sref = write(catalog_root, SENSITIVITY, sensitivity)
    companion = write_companion_ple(catalog_root, spec.get("companion_ple_mode"), components["ple"])
    backings = _resident_backings(priced, pin(base, spec["variants"]["blackwell"]["prices"]).path, expected)
    serving = dict(schema=f"{SCHEMA}.serving.v1", config=config, quantization=quant, manifest=manifest, shards=recipe,
                   common_engine_args=common_args + option_args(options),
                   mtp_duplicate_bytes=mtp_duplicate, block_owners=owners,
                   fixed_blocks={shard: block for (block, _), shard in all_fixed.items()},
                   fixed_source=fixed_source, resident_backings=backings,
                   config_sha256=codec.sha256(config), optional_residency=residency)
    mref = write(catalog_root, SERVING, codec.encoded(serving))
    priced_frames = {shard: (dict(lookup_source=fixed_source["lookup_source"],
                                  **({"host_pinned": recipe[shard]["host_pinned"]} if fmt == HOST_BF16_FORMAT else {}),
                                  **({"embed_placement": recipe[shard]["embed_placement"]}
                                     if "embed_placement" in recipe[shard] else {}))
                             if fmt in RAW_EMBEDDING_FORMATS else frame_price_identity(priced["frames"][f"{fmt}/{block}"]))
                     | frame_module_identity(*owners[block])
                     for (block, fmt), shard in (expected | fixed).items()}
    for (block, _), shard in extra_fixed.items():
        native = owners[block][0]
        mod = recipe[shard]["modules"][native]
        priced_frames[shard] = frame_identity(mod, operative_frame_scales(native, mod)) | frame_module_identity(*owners[block])
    for (block, fmt), shard in expected.items():
        if "reference_operators" in priced["frames"][f"{fmt}/{block}"]:
            # Intake verified the modeled fields. Bind the full exported roles in the catalog.
            native = owners[block][0]
            priced_frames[shard]["roles_sha256"] = codec.sha256(recipe[shard]["modules"][native]["roles"])
        if fmt in mixed_formats:
            priced_frames[shard].update(role_formats_sha256=fmt, role_units=recipe[shard]["role_units"])
    flagship = campaign_label(spec["flagship"])
    index = dict(schema=INDEX_SCHEMA, catalog_revision="catalog", sensitivity_sha256=sref["sha256"],
                 priced_frames_sha256=codec.sha256(priced_frames),
                 fixed_source_sha256=codec.sha256(fixed_source),
                 resident_backings_sha256=codec.sha256(backings),
                 optional_residency_sha256=codec.sha256(residency),
                 serving_sha256=mref["sha256"], stage0_2=provenance, text_only_engine_args=text_args,
                 common_engine_args=common_args, engine_options=options, flagship=flagship, tiers={})
    if "parallelism" in manifest:
        index["parallelism"] = manifest["parallelism"]
    if "campaign" in spec:
        index["package_sha256"] = codec.sha256(spec)
    if "repo_id" in spec:
        index.update(**publication, weight_content_schema=shipcard.WEIGHT_CONTENT_MANIFEST_SCHEMA)
    if "flagship_engine_args" in spec:
        index["flagship_engine_args"] = spec["flagship_engine_args"]
    if serve_env:
        index["serving_env"] = serve_env
    if not eager or eager != default_enforce_eager(serve_env, options):
        index["enforce_eager"] = eager
    catalog = CheckpointCatalog(codec.encoded(index), sensitivity)
    index["tiers"], choices, ladders = catalog_tiers(catalog, spec, release_rows)
    if ladders:
        index["release_ladders"] = ladders
    if flagship.endswith("-mtp") and (refusal := components["mtp"]["refusal"]):
        raise ValueError(refusal)
    require(flagship in choices, "flagship must name a catalog tier")
    if receipts := load_memory_receipts(spec, base, choices, flagship=flagship, eager=eager):
        index["memory_receipts"] = receipts
        for tier_name, record in receipts.items():
            apply_peak_memory(index["tiers"][tier_name], record)
    catalog = CheckpointCatalog(codec.encoded(index), sensitivity)
    native = {name: choices[name] for name, tier in index["tiers"].items() if tier["native_revision"]}
    require(flagship in native, "flagship must load with zero engine arguments beyond declared launch options")
    write(catalog_root, INDEX, codec.encoded(index))
    _publish_revisions(output, catalog_root, catalog, serving, native | {"main": choices[flagship]},
                       companion, base, spec.get("shipcards", {}), shipcard)
    verify_revision_trees(output, shipcard=shipcard, stored_blobs=stored_blobs)
