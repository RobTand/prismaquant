"""Package replayed PACT campaigns into a catalog and native Hugging Face revisions."""

from contextlib import ExitStack

from . import io_rs
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .file_identity import file_stat_signature
from .pact_campaign_io import read_pin, require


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
    from collections import defaultdict
    from pathlib import Path

    from .companion_ple import require_universal_ple
    from .ngram_source import table_tensors, validate_table_headers
    from .pact_campaign_plan import checkpoint_parameter_counts, output_head_tensor
    from .pact_campaign_roles import optional_component, qwen4_mtp_shares_vocab
    from .pact_checkpoint_catalog import HEADS, available_heads, flat_filename, mtp_head_error
    from .pact_checkpoint_files import checked_tensor_header, freeze_file, require_fixed_source_bytes, tensor_parts
    from .pact_embedding import embedding_partition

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
        duplicate = sum(embedding_partition(rows, 1, 0)[0] * cols * element_bytes for rows, cols, element_bytes in vocab)
    return shards, components, duplicate


def package_campaign(spec, base, output, *, shipcard=None):
    """Reject old frame catalogs. PQX compiles releases from a pinned pool."""
    if "plan_inputs" in spec:
        require(read_pin(base, spec["plan_inputs"]).get("lane") == "pqx", "package requires a PQX plan")
    raise ValueError("use pqx_compile.compile_pqx_checkpoint for PQX releases")
