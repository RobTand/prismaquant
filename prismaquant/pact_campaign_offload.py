"""Compose regular-file checkpoint views for a body export and shared tables."""
from collections import defaultdict
from concurrent.futures import wait
from contextlib import ExitStack, contextmanager
import errno
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import stat
from threading import Condition, current_thread

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_digest_sha256hex, file_range_sha256hex, file_sha256hex
from .file_identity import file_stat_signature
from .digests import DIRECT_ASCII_SPACED_STRICT, FILE_BLOCK_BYTES, IncrementalSha256
from .ngram_source import _ngram_layout, table_patterns, table_tensors, validate_table_headers
from .safetensors_header import read_descriptor_header, validate_header_spans
from .staged_manifest import open_directory, open_regular
from .pact_campaign_ranks import campaign_rank_count, expert_ranks, producer_parallelism
from .pact_campaign_io import bind_source, campaign_json, checkpoint_reference_paths, pin, read_pin, require, source_model_config, write
from .pact_campaign_roles import validate_serving_targets
from .pact_embedding import HOST_BF16_FORMAT, RAW_EMBEDDING_FORMATS, host_pinned_modules, is_raw_embedding_format, selected_format
from .pact_platform_tiers import resolve_unified_memory
from .pact_checkpoint_files import authenticated_tables, bind_stored_blob
from .pact_campaign_io import embedding_catalog, read_wire_receipt, require_wire_image as require_wire_image
from .source_read_plan import read_safetensors_header, read_tensor_header, tensor_span
from .streamed_model_identity import sha256_files

from .pact_campaign_io import INDEX, bind_body, export_environment, export_source, loader_inventory, readonly_files
from .pact_campaign_io import carry_shard_digests, regular_shards, require_shard_digests, verify_pin


def _generation(path, source, before):
    require(file_stat_signature(os.fstat(source.fileno())) == before == file_stat_signature(path.lstat()),
            f"shard changed during read at {path}")


def _header(fd, path, *, consume=None):
    header, base, size = read_descriptor_header(fd, loads=campaign_json, consume=consume)
    spans = validate_header_spans(header, data_bytes=size - base, where=str(path))
    header.pop("__metadata__", None)
    return header, base, size, spans


def _shard_header(path, names, size=None):
    with os.fdopen(open_regular(path.absolute()), "rb") as source:
        before = file_stat_signature(os.fstat(source.fileno()))
        require(size is None or type(size) is int and size == before[2], f"shard size differs at {path}")
        header, _, _, _ = _header(source.fileno(), path)
        require(header.keys() == names, f"tensor roster differs at {path}")
        _generation(path, source, before)
        return header


def _by_file(mapping):
    shards = defaultdict(set)
    for key, name in mapping.items():
        require(Path(name).name == name, "source shard name must be flat")
        shards[name].add(key)
    return shards


def _shard_layout(header, keys):
    return {key: [row["dtype"], row["shape"], end - start] for key, row in header.items()
            if key in keys for start, end in [row["data_offsets"]]}


def _tensor_layout(root, mapping, keys, sizes=None):
    """Check the entire layout of each selected shard without reading tensor bytes."""
    keys = set(keys)
    if sizes is not None:
        require(isinstance(sizes, dict) and sizes.keys() == set(mapping.values())
                and all(type(n) is int and n > 0 for n in sizes.values()), "invalid shard sizes")
    require(keys <= mapping.keys(), f"missing passthrough tensors: {sorted(keys - mapping.keys())}")
    layout = {}
    for name, names in _by_file(mapping).items():
        if selected := keys & names:
            header = _shard_header(root / name, names, sizes[name] if sizes is not None else None)
            layout.update(_shard_layout(header, selected))
    return layout


def _shared_digest(path, expected, lease=None, *, authenticated=None):
    """Reuse the current source snapshot or the proof for a sealed generation."""
    with os.fdopen(open_regular(path.absolute()), "rb") as source:
        info = os.fstat(source.fileno())
        signature = file_stat_signature(info)
        sealed = None if info.st_mode & 0o222 else dict(generation=list(signature), sha256=expected)
        if signature != authenticated and (not sealed or sealed != lease):
            require(file_digest_sha256hex(source) == expected, f"shared shard digest differs at {path}")
        _generation(path, source, signature)
        return sealed


def _split_planes(path, directory, names, tables):
    """Stream the two output files in the physical order of the source planes."""
    from .io_engine import ordered_io_windows

    with ExitStack() as stack:
        source = stack.enter_context(os.fdopen(open_regular(path), "rb"))
        fd = source.fileno()
        before = file_stat_signature(os.fstat(fd))
        whole = IncrementalSha256()
        header, base, _, spans = _header(fd, path, consume=lambda prefix, blob: whole.update(prefix + blob))
        require(header.keys() == names, f"source roster differs at {path}")
        outputs, planes, files = {}, {}, {}
        ordered = [((base + start, base + end), key) for start, end, key in spans]
        for selected, filename in ((tables, "tables-" + path.name), (names - tables, "body-" + path.name)):
            layout, offset = {}, 0
            for (start, end), key in ordered:
                if key in selected:
                    layout[key] = dict(header[key], data_offsets=[offset, offset + end - start])
                    offset += end - start
            raw = codec.encoded(layout)
            raw += b" " * (-len(raw) % 8)
            head = len(raw).to_bytes(8, "little") + raw
            target = stack.enter_context((directory / filename).open("xb"))
            digest = IncrementalSha256()
            require(target.write(head) == len(head), "short split header write")
            digest.update(head)
            outputs[filename] = target, digest
            for key, row in layout.items():
                planes[key] = dict(file=filename, dtype=row["dtype"], shape=row["shape"],
                                   split_range=[len(head) + n for n in row["data_offsets"]])
        for (start, end), key in ordered:
            plane = planes[key]
            target, digest = outputs[plane["file"]]
            span = IncrementalSha256()
            def submit(pool, offset):
                return pool.submit(os.pread, fd, min(FILE_BLOCK_BYTES, end - offset), offset).result
            for offset, chunk in ordered_io_windows(range(start, end, FILE_BLOCK_BYTES), submit, 2):
                require(len(chunk) == min(FILE_BLOCK_BYTES, end - offset) and target.write(chunk) == len(chunk),
                        f"short plane transfer at {key}")
                whole.update(chunk)
                digest.update(chunk)
                span.update(chunk)
            # The exact write and the source read share this byte span.
            plane.update(source_range=[start, end], bytes=end-start, source_sha256=span.hexdigest(),
                         split_sha256=span.hexdigest())
        for name, (target, digest) in outputs.items():
            target.flush()
            os.fsync(target.fileno())
            os.fchmod(target.fileno(), 0o444)
            files[name] = dict(sha256=digest.hexdigest(), generation=file_stat_signature(os.fstat(target.fileno())))
        _generation(path, source, before)
    return dict(sha256=whole.hexdigest(), generation=before, planes=planes, files=files)


# A hard link that the file system refuses falls back to a copy.
_LINK_REFUSALS = (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EROFS, errno.EMLINK, errno.ENOTSUP, errno.EOPNOTSUPP)


def _same_filesystem(info, directory):
    return info.st_dev == os.stat(directory).st_dev


def _kernel_copy(source, target, size):
    """``copy_file_range`` shares blocks where the file system can (ZFS block cloning). ``sendfile`` crosses file systems."""
    done, clone = 0, getattr(os, "copy_file_range", None)
    while done < size:
        try:
            count = clone(source, target, size - done, done, done) if clone else os.sendfile(target, source, done, size - done)
        except OSError as exc:
            if not clone or exc.errno not in (errno.EXDEV, errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                raise
            clone = None
            os.lseek(target, done, os.SEEK_SET)
            continue
        require(count > 0, "short checkpoint copy")
        done += count


def _seal_file(target):
    target.flush()
    os.fchmod(target.fileno(), 0o444)
    os.fsync(target.fileno())


@contextmanager
def _place_source(path, dest, *, stream=False):
    """Place a source file at ``dest`` and never write the source.

    Only a sealed source (no write bits) on the same file system is hard-linked; any other source keeps its link
    count and ctime. A copy uses ``copy_file_range`` when available. Across file systems the kernel
    copies, or, with ``stream``, the caller writes each byte that it reads into the yielded target. Yield the open
    source, that target or None, and the source generation, and check that generation again on exit.
    """
    with ExitStack() as stack:
        source = stack.enter_context(os.fdopen(open_regular(path), "rb"))
        info = os.fstat(source.fileno())
        same, target, linked = _same_filesystem(info, dest.parent), None, False
        if same and not info.st_mode & 0o222:
            try:
                os.link(path, dest, follow_symlinks=False)
                linked = True
            except OSError as exc:
                if exc.errno not in _LINK_REFUSALS:
                    raise
        if linked:
            info = os.fstat(source.fileno())  # The link changed the source ctime.
        else:
            target = stack.enter_context(dest.open("xb"))
            if same or not stream:
                _kernel_copy(source.fileno(), target.fileno(), info.st_size)
                _seal_file(target)
                target = None
        before = file_stat_signature(info)
        yield source, target, before
        if target is not None:
            _seal_file(target)
        _generation(path, source, before)


def _dedicated_table(path, dest):
    """Place one table shard and hash each of its bytes once. Return both generations, the digest and the header."""
    digest = IncrementalSha256()
    with _place_source(path, dest, stream=True) as (source, target, before):
        def consume(chunk):
            digest.update(chunk)
            require(target is None or target.write(chunk) == len(chunk), f"short table copy at {dest}")
        header, base, size, _ = _header(source.fileno(), path, consume=lambda prefix, blob: consume(prefix + blob))
        source.seek(base)
        for offset in range(base, size, FILE_BLOCK_BYTES):
            count = min(FILE_BLOCK_BYTES, size - offset)
            chunk = source.read(count)
            require(len(chunk) == count, f"short shard read at {path}")
            consume(chunk)
    return [list(before), list(file_stat_signature(dest.lstat()))], digest.hexdigest(), header


def _kept_directories(model, config):
    """The top-level checkpoint directories that hold a reference or prompt-encoder file the profile names."""
    kept = {Path(name).parts[0] for name in checkpoint_reference_paths(model, config) if len(Path(name).parts) > 1}
    for name in kept:
        require(name not in (".", "..") and stat.S_ISDIR((model / name).lstat().st_mode),
                f"invalid checkpoint directory {name}")
    return kept


def prepare_table_shards(model, output, *, file_backed_tables=None):
    """Publish one checkpoint view and its disk_offload pins before campaign planning."""
    model, output = Path(model).absolute(), Path(output).absolute()
    config = (model / "config.json").read_bytes()
    patterns = table_patterns(file_backed_tables, campaign_json(config))
    require(patterns, "missing file_backed_tables")
    mapping = loader_inventory(model)
    tables = table_tensors(mapping, patterns)
    by_file = _by_file(mapping)
    origin = dict(model=str(model), config_sha256=bytes_sha256hex(config), index_sha256=codec.sha256(mapping),
                  file_backed_tables=list(patterns))
    kept = _kept_directories(model, campaign_json(config))

    def generations(root, *, strict=False, prefix=""):
        entries = {}
        for path in root.iterdir():
            info = path.lstat()
            name = prefix + path.name
            if stat.S_ISDIR(info.st_mode) and (prefix or path.name in kept):
                entries.update(generations(path, strict=strict, prefix=name + "/"))
                continue
            regular = stat.S_ISREG(info.st_mode)
            require(regular or not strict, f"invalid table preparation entry at {path}")
            if name != "table-preparation.json" and (regular or (not strict and path.is_file())):
                entries[name] = list(file_stat_signature(info))
        return entries

    if output.exists() or output.is_symlink():
        marker = output / "table-preparation.json"
        require(stat.S_ISDIR(output.lstat().st_mode) and marker.exists()
                and stat.S_ISREG(marker.lstat().st_mode) and not marker.lstat().st_mode & 0o222,
                "missing sealed table preparation")
        saved = campaign_json(marker.read_bytes())
        require(saved["origin"] == origin and saved["request"]["model"] == str(output)
                and saved["source"] == generations(model) and saved["view"] == generations(output, strict=True),
                "stale table preparation")
        return saved["request"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as pending:
        root = Path(pending)
        splits, placed, hashes, headers = {}, {}, {}, {}

        def place(relative):
            """Copy or link one source file. Record its source generation before the copy and the view's after."""
            with _place_source(model / relative, root / relative) as (_, _, before):
                pass
            placed[str(relative)] = [list(before), list(file_stat_signature((root / relative).lstat()))]
        for name, keys in by_file.items():
            path = model / name
            selected = keys & tables.keys()
            require(stat.S_ISREG(path.lstat().st_mode), f"invalid source shard at {path}")
            if selected and selected != keys:
                split = splits[name] = _split_planes(path, root, keys, selected)
                for key, plane in split["planes"].items():
                    mapping[key] = plane["file"]
                dest = mapping[next(iter(selected))]
                current, hashes[dest] = read_tensor_header(root / dest), split["files"][dest]["sha256"]
            elif selected:
                dest = name
                placed[dest], hashes[dest], current = _dedicated_table(path, root / dest)
            else:
                place(name)
                continue
            require(current.keys() == selected, f"wrong shared shard roster at {dest}")
            headers.update(current)
        validate_table_headers(headers, offload=True)
        for path in model.iterdir():
            if path.name != INDEX and path.suffix in (".json", ".txt", ".jinja", ".model"):
                require(stat.S_ISREG(path.lstat().st_mode), f"invalid checkpoint metadata at {path}")
                place(path.name)
        for name in sorted(kept):
            for directory, subdirectories, files in os.walk(model / name):
                relative = Path(directory).relative_to(model)
                (root / relative).mkdir()
                for entry in (*subdirectories, *files):
                    info = (Path(directory) / entry).lstat()
                    require(stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode),
                            f"invalid checkpoint entry at {relative / entry}")
                for file in files:
                    place(relative / file)
        def seal(name, value):
            ref = write(root, name, codec.encoded(value))
            fd = open_regular(root / name)
            try:
                os.fchmod(fd, 0o444)
                os.fsync(fd)
            finally:
                os.close(fd)
            return dict(ref, path=str(output / name))
        seal(INDEX, dict(weight_map=mapping))
        index = seal("ngram.index.json", dict(weight_map={k: mapping[k] for k in tables}))
        sums = seal("table-sha256.json", hashes)
        _, _, layout = _ngram_layout(root, root, patterns)
        binding = seal("row-binding.json", dict(layout_sha256=layout, shard_sha256=hashes,
                       content_sha256=DIRECT_ASCII_SPACED_STRICT.sha256(hashes), split_sources=splits))
        request = dict(model=str(output), file_backed_tables=list(patterns),
                       disk_offload=dict(index=index, sha256sums=sums, row_binding=binding))
        source, view = generations(model), generations(root, strict=True)
        for name, split in splits.items():
            require(source[name] == list(split["generation"]) and all(
                view[k] == list(v["generation"]) for k, v in split["files"].items()), "source changed during split")
        # A source changed after its copy, or a view file after its placement, would publish a stale view.
        require(all([source.get(name), view.get(name)] == generations for name, generations in placed.items()),
                "placed file or shard changed during preparation")
        require((model / "config.json").read_bytes() == config and codec.sha256(loader_inventory(model)) == origin["index_sha256"],
                "checkpoint changed during split")
        seal("table-preparation.json", dict(request=request, origin=origin, source=source, view=view))
        with ExitStack() as stack:
            directory = open_directory(root)
            stack.callback(os.close, directory)
            parent = open_directory(output.parent)
            stack.callback(os.close, parent)
            os.fsync(directory)
            root.rename(output)
            os.fsync(parent)
    return request


def _shared_sizes(shared):
    return {name: ref.get("bytes", Path(ref["source"]).lstat().st_size) for name, ref in shared["files"].items()}


def _shared_layout(shared, sizes):
    """Check each shared shard against the pinned size and the source tensor roster."""
    shards = _by_file(shared["weight_map"])
    require(isinstance(sizes, dict) and shards.keys() == sizes.keys() == shared["files"].keys()
            and all(type(n) is int and n > 0 for n in sizes.values()), "shared shard inventory differs")
    layout = {}
    for name, keys in shards.items():
        path = Path(shared["files"][name]["source"])
        layout.update(_shard_layout(_shard_header(path, keys, sizes[name]), keys))
    if "payload_bytes" in shared:
        require(sum(row[2] for row in layout.values()) == shared["payload_bytes"], "shared table layout differs")
    return layout


def _check_shared_layout(shared, proof):
    require(codec.sha256(_shared_layout(shared, proof.get("shared_sizes"))) == proof.get("shared_layout_sha256"),
            "shared table layout differs")


def bind_shared_view(shared, checkpoint, active, *, proof=None, source=None, file_hashes=None, replica_binding=None):
    paths = [checkpoint/filename for filename in shared["files"]]
    readonly_files(paths)
    if proof is not None:
        _check_shared_layout(shared, proof)
    else:
        _shared_layout(shared, _shared_sizes(shared))
    # open_replica already checked the file generations against the pinned receipt.
    if replica_binding is not None and "shard_sha256" in replica_binding:
        require(replica_binding["shard_sha256"] == {k: v["sha256"] for k, v in shared["files"].items()},
                "replica shard pins differ from the campaign")
    if source is not None:
        known = {p: file_hashes[p.name] for p in paths if p.name in file_hashes and p.samefile(source / p.name)}
        pending = [p for p in paths if p not in known]
        known.update(zip(pending, sha256_files(pending)))
        for path, digest in known.items():
            require(digest == shared["files"][path.name]["sha256"], f"changed served BF16 rows in {path.name}")
    for key, filename in shared["weight_map"].items():
        require(active[key] == filename and (checkpoint / filename).samefile(shared["files"][filename]["source"]),
                f"checkpoint did not mount the shared rows for {key}")


def bind_teacher_view(plan, checkpoint, file_hashes):
    """Bind the vLLM BF16 teacher's body and row files to the authenticated source."""
    source = Path(plan["model"])
    shared = plan["shared_files"]
    require(file_sha256hex(source / "config.json") == file_sha256hex(checkpoint / "config.json"),
            "BF16 teacher configuration differs")
    index = "model.safetensors.index.json"
    original = campaign_json((source / index).read_bytes())["weight_map"]
    active = campaign_json((checkpoint / index).read_bytes())["weight_map"]
    require(original.keys() == active.keys(), "BF16 teacher population differs")
    bind_shared_view(shared, checkpoint, active, source=source, file_hashes=file_hashes)
    # Unchanged body files bind by their whole-file digest. The split shard binds by tensor.
    split = {original[key] for key in shared["weight_map"]}
    verified = {}
    headers = {}
    for key in original.keys() - shared["weight_map"].keys():
        pair = source / original[key], checkpoint / active[key]
        if pair not in verified:
            verified[pair] = pair[0].samefile(pair[1]) or (original[key] not in split
                             and file_sha256hex(pair[1]) == file_hashes[original[key]])
        if verified[pair]:
            continue
        spans = []
        for path in pair:
            if path not in headers:
                headers[path] = read_safetensors_header(str(path))
            spans.append(tensor_span(*headers[path], str(path), key))
        require(all(headers[pair[0]][0][key][k] == headers[pair[1]][0][key][k] for k in ("dtype", "shape"))
                and len({file_range_sha256hex(path, start, end-start) for path, start, end in spans}) == 1,
                f"BF16 teacher body differs for {key}")


def passthrough_identity(root, mapping, keys):
    """Map each key to its dtype, shape and payload SHA-256. Read each header once and hash spans on the IO pool."""
    headers, spans = {}, {}
    for key in sorted(keys):
        require(key in mapping and Path(mapping[key]).name == mapping[key], f"missing passthrough {key}")
        path = root / mapping[key]
        if path not in headers:
            headers[path] = read_safetensors_header(str(path))
        header = headers[path]
        _, start, end = tensor_span(*header, str(path), key)
        spans[key] = header[0][key], path, start, end
    digests = each_on_io_pool(lambda span: file_range_sha256hex(span[1], span[2], span[3] - span[2]), spans.values(),
                              weigh=lambda span: span[3] - span[2])
    return {key: [row["dtype"], row["shape"], digest] for (key, (row, *_)), digest in zip(spans.items(), digests)}


def authenticated_fixed_source(plan, expected_files):
    from tessera.checkpoint_identity import SourceSnapshot, source_identity
    from tessera.source_digest_cache import SourceDigestCache

    model = Path(plan["model"])
    snapshot = SourceSnapshot(model, SourceDigestCache.fingerprint)
    source = source_identity(model, snapshot=snapshot)
    bind_source(plan, source, expected_files)
    keys = set(plan["fixed_source_bytes"])
    if set(RAW_EMBEDDING_FORMATS).intersection((emb := plan.get("embedding", {})).get("formats", ())):
        keys.add(emb["tensor"])
    identities = passthrough_identity(model, source["tensors"], keys)
    config = source_model_config(plan)
    snapshot.require_unchanged()
    return identities, config


def mtp_source_stamp(override):
    """Validate the spec's MTP source and return its catalog stamp."""
    require(isinstance(override, dict), "invalid MTP source")
    revision, files, directory = (override.get(key) for key in ("revision", "files", "directory"))
    require(isinstance(revision, str) and revision and not revision.isspace() and isinstance(files, dict) and files
            and all(isinstance(name, str) and Path(name).name == name and isinstance(digest, str)
                    for name, digest in files.items())
            and isinstance(directory, str) and directory and ".." not in Path(directory).parts, "invalid MTP source")
    return dict(revision=revision, files=dict(sorted(files.items())))


def read_mtp_source(plan, base, override, copy=None):
    """Read each pinned MTP source shard once; return its stamp, tensor map and tensor identities."""
    from .pact_checkpoint_files import checked_tensor_header, pinned_shard_identities

    stamp = mtp_source_stamp(override)
    model, root, mapping, layouts = Path(plan["model"]), base / override["directory"], {}, {}
    for name in stamp["files"]:
        layout = layouts[name] = {key: row for key, row in checked_tensor_header(str(model / name))[0].items()
                                  if key != "__metadata__"}
        require(mapping.keys().isdisjoint(layout), f"duplicate tensor in MTP source shard {name}")
        mapping.update(dict.fromkeys(layout, name))
    shards = each_on_io_pool(
        lambda item: pinned_shard_identities(root / item[0], item[1], layouts[item[0]], copy and copy / item[0]),
        stamp["files"].items(), weigh=lambda item: file_weight(root / item[0]))
    return stamp, mapping, {key: row for shard in shards for key, row in shard.items()}


def mtp_source_identities(plan, base, override, source_files, identities):
    """Take MTP identities from a second source whose other bytes equal the plan source."""
    from .pact_campaign_roles import optional_component

    stamp = mtp_source_stamp(override)
    require(stamp["files"].keys() <= source_files.keys(), "MTP source files must be plan source shards")
    raw = {}
    for name in ("config.json", INDEX):
        try:
            with os.fdopen(open_regular(str(base / override["directory"] / name)), "rb") as handle:
                raw[name] = handle.read()
        except FileNotFoundError:
            require(name == INDEX, "MTP source has no config.json")
    require(bytes_sha256hex(raw["config.json"]) == plan["config_sha256"]
            and (bytes_sha256hex(raw[INDEX]) if INDEX in raw else None) == plan["index_sha256"],
            "MTP source config or index differs from the plan source")
    # The checkpoint's capabilities name its MTP prefixes. The config is the plan's own config.
    config = campaign_json(raw["config.json"])
    _, mapping, new = read_mtp_source(plan, base, override)
    mtp = {key for key in identities.keys() | new.keys() if optional_component(key, config) == "mtp"}
    require(mtp and mtp <= new.keys() & identities.keys(), "MTP source shards must hold every passthrough MTP tensor")
    old = passthrough_identity(Path(plan["model"]), mapping, mapping)
    changed = sorted(key for key in new if key not in mtp and old[key] != new[key])
    require(not changed, f"MTP source changes non-MTP tensors {changed}")
    return stamp, identities | {key: new[key] for key in mtp}


def composed_index(layout, mapping, shared):
    payload = sum(row[2] for row in layout.values())
    return dict(metadata=dict(total_size=payload+shared["payload_bytes"]), weight_map=mapping | shared["weight_map"])


def read_rank_frame_receipt(plan, modules, checkpoint, campaign):
    from .pact_campaign_io import runtime_command

    tp = plan["tensor_parallel"]
    if tp == 1:
        # TP1 plans omit the shapes that the frame slicer needs.
        plan = dict(plan, rank_shapes={unit: [role["rows"], role["cols"]] for info in modules.values()
                    for unit, role in zip(info["member_order"], info["source_roles"], strict=True)})
    frames = runtime_command(["-m", "tools.pact_runtime_rank_frames"],
                             dict(plan=plan, modules=modules, checkpoint=str(checkpoint), campaign=campaign))
    require(len(frames) == tp, "incomplete producer TP frames")
    if plan.get("expert_parallel", 1) == 1:
        return frames
    result = []
    for rank, owned in enumerate(expert_ranks(plan)):
        local = frames[rank % tp].copy()
        for name, ids in owned.items():
            roles = modules[name]["roles"]
            selected = [r for r in roles if r["expert"] in ids]
            keys = {r["wire"] for r in selected}
            require({r["expert"] for r in selected} == set(ids)
                    and keys.isdisjoint(r["wire"] for r in roles if r["expert"] not in ids)
                    and {r["wire"] for r in roles} == local[name].keys(), "ambiguous EP wire ownership")
            local[name] = {k: local[name][k] for k in keys}
        result.append(local)
    return result


def bind_export(checkpoint, plan, binding, *, composed=True, modules=None, campaign=None):
    """Check the files that the loader will open against the completed export."""
    for name in ("config.json", INDEX, "tessera_serving_manifest.json"):
        if os.path.lexists(checkpoint / name):
            verify_pin(checkpoint, dict(path=name))
    manifest = (read_pin(checkpoint, dict(path="tessera_serving_manifest.json", sha256=binding["manifest_sha256"]))
                if "manifest_sha256" in binding else None)
    authenticated_tables(checkpoint, manifest, binding=binding)
    mapping = loader_inventory(checkpoint)
    index = checkpoint/INDEX
    shared = plan["shared_files"] if composed else {}
    expected_index = binding["index_sha256" if composed else "body_index_sha256"]
    require("file_digest" not in binding and binding["files"].keys() == set(binding["tensors"].values())
            and binding["files"].keys().isdisjoint(shared.get("files", {}))
            and binding["tensors"].keys().isdisjoint(shared.get("weight_map", {}))
            and mapping == binding["tensors"] | shared.get("weight_map", {})
            and (file_sha256hex(index) if index.exists() else None) == expected_index
            and file_sha256hex(checkpoint/"config.json") == binding["config_sha256"],
            "served body or configuration differs from export")
    files, tensors = binding["files"], binding["tensors"]
    require_shard_digests(files)
    sizes = binding.get("file_sizes")
    layout = _tensor_layout(checkpoint, tensors, tensors, sizes)
    if "file_sizes" in binding or "tensor_layout_sha256" in binding:
        require(sizes is not None and codec.sha256(layout) == binding.get("tensor_layout_sha256"),
                "served body layout differs from export")
    if not composed:
        return layout
    if shared:
        legacy = sizes is None and "shared_sizes" not in binding and "shared_layout_sha256" not in binding
        bind_shared_view(shared, checkpoint, mapping, proof=None if legacy else binding)
    if campaign_rank_count(plan) > 1:
        require(campaign is not None, "missing rank-frame campaign inputs")
        observed = read_rank_frame_receipt(plan, modules, checkpoint, campaign)
        require(observed == binding["rank_frames"], "served rank frames or roles differ from producer")
        if plan.get("expert_parallel", 1) > 1:
            require(codec.encoded(binding.get("parallelism")) == codec.encoded(producer_parallelism(plan, observed)),
                    "served EP ranks differ from producer")
        return observed


def body_source(spec, base, output):
    """Create the body-only source once. The OCI mounts supply the unmodified shards."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    plan = read_pin(base, spec["plan_inputs"])
    model = Path(plan["model"])
    shared = plan["shared_files"]
    skip = set(shared["weight_map"])
    from tessera.checkpoint_identity import SourceSnapshot, source_identity
    from tessera.source_digest_cache import SourceDigestCache
    snapshot = SourceSnapshot(model, SourceDigestCache.fingerprint)
    expected = read_pin(base, spec["source_files"])
    require(regular_shards(model) == expected.keys(), "original body source identity differs")
    original = source_identity(model, snapshot=snapshot, verify_digests=False)
    sizes = carry_shard_digests(original, expected)
    bind_source(plan, original, expected)
    src = original["tensors"]
    require(skip and skip <= src.keys(), "offloaded tensors differ from source")
    layout = _tensor_layout(model, src, src, sizes)
    shared_sizes = _shared_sizes(shared)
    rows = _shared_layout(shared, shared_sizes)
    require(rows == {key: layout.pop(key) for key in skip}, "shared table layout differs")
    mapping, mounts, files, file_sizes = {}, {}, {}, {}
    for name, tensors in _by_file(src).items():
        keep = tensors - skip
        if not keep:
            if all(shared["weight_map"][k] == name for k in tensors):
                require(expected[name] == shared["files"][name]["sha256"], f"source shard differs at {name}")
            continue
        path = model / name
        if keep != tensors:
            mounts[name] = name
            with safe_open(path, framework="pt", device="cpu") as handle:
                save_file({k: handle.get_tensor(k) for k in sorted(keep)}, output / name)
            # Tessera compares the manifest with the actual body, including a new split shard.
            files[name] = file_sha256hex(output / name)
            file_sizes[name] = (output / name).stat().st_size
        else:
            mounts[name] = str(path)
            files[name], file_sizes[name] = expected[name], sizes[name]
        mapping.update(dict.fromkeys(keep, name))
    total = sum(row[2] for row in layout.values())
    index = write(output, INDEX, codec.encoded(dict(metadata=dict(total_size=total), weight_map=mapping)))
    for path in model.iterdir():
        if path.suffix in (".json", ".txt", ".jinja", ".model") and path.name != "model.safetensors.index.json":
            mounts[path.name] = str(path)
    mounts[INDEX] = INDEX
    write(output, "mounts.json", codec.encoded({k:dict(source=v, read_only=True) for k,v in mounts.items()}))
    fixed = plan["fixed_source_bytes"].keys() - skip
    write(output, "shared_proof.json", codec.encoded(dict(plan_inputs_sha256=spec["plan_inputs"]["sha256"],
          source_files=spec["source_files"]["sha256"], body_index_sha256=index["sha256"], tensors=mapping,
          files=files, file_sizes=file_sizes, body_layout_sha256=codec.sha256(layout),
          shared_sizes=shared_sizes, shared_layout_sha256=codec.sha256(rows),
          passthrough={key: layout[key] for key in fixed})))
    snapshot.require_unchanged()


def _check_body_layout(root, proof):
    layout = _tensor_layout(root, proof["tensors"], proof["tensors"], proof["file_sizes"])
    require(codec.sha256(layout) == proof["body_layout_sha256"], "body tensor layout differs")
    return layout


def body_view(spec, base, output):
    """Hard-link the pinned body mounts into one host directory and prove it against the body proof.

    Run once per body source, before any host export: each link changes the
    ctime of a source shard, which the source snapshot and the digest cache
    key on. The digest cache records a shard only once its ctime is older than
    its quiescence window, so the first export after that window records the
    digests and later exports reuse them.
    """
    from tessera.checkpoint_identity import SourceSnapshot, source_identity
    from tessera.source_digest_cache import SourceDigestCache

    plan = read_pin(base, spec["plan_inputs"])
    mounts = pin(base, spec["checkpoint_mounts"])
    for name, entry in read_pin(base, spec["checkpoint_mounts"]).items():
        require(Path(name).name == name and entry["read_only"] is True, "invalid checkpoint mount")
        os.link(verify_pin(mounts.path.parent, {"path": entry["source"]}), output / name, follow_symlinks=False)
    snapshot = SourceSnapshot(output, SourceDigestCache.fingerprint)
    proof = read_pin(base, spec["shared_proof"])
    require(regular_shards(output) == proof["files"].keys(), "body shard inventory differs")
    identity = source_identity(output, snapshot=snapshot, verify_digests=False)
    carry_shard_digests(identity, proof["files"], proof["file_sizes"])
    bind_body(spec, plan, identity, proof)
    _check_body_layout(output, proof)
    snapshot.require_unchanged()


def arm_view(spec, base, output):
    """Add shared shard mounts to an exported body without copying a tensor per arm."""
    plan = read_pin(base, spec["plan_inputs"])
    shared = plan["shared_files"]
    proof = read_pin(base,spec["shared_proof"])
    require(proof["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"],
            "shared shards do not match the body-source preparation")
    body = (base / spec["body"]).absolute()
    if "export_binding" in spec:
        binding = read_pin(base, spec["export_binding"])
        require(binding["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                and binding["source_files_sha256"] == proof["source_files"], "different body export")
        layout = bind_export(body, plan, binding, composed=False)
        mapping = binding["tensors"]
    else:
        require(spec["body_index"]["sha256"] == proof["body_index_sha256"], "teacher body index differs")
        mapping = read_pin(body, spec["body_index"])["weight_map"]
        require(mapping == proof["tensors"] and regular_shards(body) == proof["files"].keys(), "teacher body roster differs")
        layout = _check_body_layout(body, proof)
    require(all(layout.get(key) == row for key, row in proof["passthrough"].items()), "body passthrough differs")
    require(mapping.keys().isdisjoint(shared["weight_map"]), "body export contains offloaded tensors")
    mounts = {p.name: str(p) for p in body.iterdir() if p.name not in (INDEX,"mounts.json","shared_proof.json") and p.is_file()}
    require(all(Path(n).name == n and n in mounts for n in mapping.values()), "incomplete body export")
    require(set(mounts).isdisjoint(shared["files"]), "shared shard collides with a body file")
    _check_shared_layout(shared, proof)
    mounts.update({name: ref["source"] for name, ref in shared["files"].items()})
    write(output, INDEX, codec.encoded(composed_index(layout, mapping, shared)))
    mounts[INDEX] = INDEX
    write(output, "mounts.json", codec.encoded({k:dict(source=v, read_only=True) for k,v in mounts.items()}))


def _stage_unit(pair, *, copy=False, verify_digests=True):
    """Hard-link one cached wire. Copy it when the wire is on another file system, or when ``copy`` is set."""
    from .pact_campaign_io import publish_wire

    path, target, size, digest = pair
    def populate(pending):
        if not copy:
            try:
                return os.link(path, pending)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
        with os.fdopen(open_regular(path.absolute()), "rb") as src, pending.open("xb") as dst:
            before = file_stat_signature(os.fstat(src.fileno()))
            require(before[2] == size, f"wire size or digest differs at {path}")
            _kernel_copy(src.fileno(), dst.fileno(), size)
            require(all(file_stat_signature(info)[:4] == before[:4] for info in
                        (os.fstat(src.fileno()), path.lstat())), f"wire changed at {path}")
    publish_wire(target, size, digest, populate, source=path, verify_digests=verify_digests)


def _link_unit(pair, *, verify_digests=True):
    """Hard-link one wire into the fresh cache directory. Return the target when it still needs a digest check.

    A wire that the file system cannot link (another device, an existing target, no permission, too many links or
    no hard links) takes the verified ``_stage_unit`` copy.
    """

    path, target, size, _ = pair
    with os.fdopen(open_regular(path.absolute()), "rb") as source:
        before = file_stat_signature(os.fstat(source.fileno()))
        require(before[2] == size, f"selected wire size or digest differs at {path}")
        try:
            os.link(path, target)
        except OSError as exc:
            if exc.errno not in (*_LINK_REFUSALS, errno.EEXIST):
                raise
            _stage_unit(pair, copy=True, verify_digests=verify_digests)
            return None
        # Each alias changes ctime. Compare the other fields on the descriptor and both names.
        require(all(file_stat_signature(info)[:4] == before[:4] for info in
                    (os.fstat(source.fileno()), path.lstat(), target.lstat())), f"wire changed at {path}")
    return pair


def _stage_cached_units(directory, catalogs, *, stored_blobs=None, verify_digests=True):
    """Keep the catalog digest for the consumer. Internal staging checks each size without rehashing the wire."""
    from .io_engine import DigestVerifyPool
    from .pact_campaign_io import catalog_roles

    units, staged, bindings, other_sources = {}, {}, [], {}
    for root, catalog, assignments in catalogs:
        for name, fmt in assignments.items():
            for row in catalog_roles(catalog, fmt, name):
                path = Path(row["rel_path"])
                if root is not None:
                    require(not path.is_absolute(), f"MTP wire path must be relative: {path}")
                    require(".." not in path.parts, f"MTP wire path escapes shard root: {path}")
                    path = root / path
                elif stored_blobs is not None:
                    bind_stored_blob(stored_blobs, row)
                digest, size = row["blob_sha256"], row["blob_bytes"]
                target = directory / (digest + ".tessera")
                if target in staged:
                    require(staged[target][2] == size, f"{name}: conflicting physical wire size")
                    if path != staged[target][0]:
                        other_sources[path, digest, digest, size] = None
                    # Tessera requires a distinct filename for every manifest unit.
                    binding = directory / f"{digest}-{len(units)}.tessera"
                    bindings.append((target, binding, size, digest))
                    target = binding
                else:
                    staged[target] = (path, target, size, digest)
                identity = row["identity"]
                require(identity["unit"] not in units, "repeated producer unit")
                units[identity["unit"]] = dict(file=target.name, blob_sha256=digest, blob_bytes=size, identity=identity)
    directory.mkdir(parents=True, exist_ok=True)

    def link(pair):
        return _link_unit(pair, verify_digests=verify_digests)

    linked = filter(None, each_on_io_pool(link, staged.values()))
    if verify_digests:
        checks = [(target, digest, digest, size) for _, target, size, digest in linked]
        with DigestVerifyPool() as verifier:
            verifier.verify([*checks, *other_sources], error_message="selected wire size or digest differs from catalog")
    else:
        for path, _, _, size in other_sources:
            verify_pin("/", dict(path=str(path.absolute()), size=size))
    each_on_io_pool(link, bindings)
    return units, [*staged, *(target for _, target, _, _ in bindings)]


def file_weight(path):
    """The bytes of a regular file for ``each_on_io_pool``, or 0. The call itself then refuses the file, in item order."""
    try:
        info = os.stat(path)
    except (OSError, ValueError):
        return 0
    return info.st_size if stat.S_ISREG(info.st_mode) else 0


def each_on_io_pool(fn, items, *, weigh=None, budget=None, limit=None):
    """Run ``fn`` on each item on the IO pool and return the results in item order.

    Raise the first failure in item order. Every call that started ends before this returns or raises. At most four
    calls for each pool thread are in flight, and at most ``limit``. ``weigh`` gives the bytes that one call moves, and
    the calls in flight stay within ``budget`` bytes: by default the host memory above the page-cache headroom, and at
    least one read block for each pool thread, so small calls stay parallel when memory is short. A call that is larger
    than the budget runs alone. A call from an IO pool thread is refused: it would wait for its own thread.
    """
    from .io_engine import ENGINE

    if current_thread().name.startswith("pq-io_"):
        raise RuntimeError("each_on_io_pool cannot run on an IO pool thread: it waits for that pool")
    items = list(items)
    weights = [0] * len(items) if weigh is None else [weigh(item) for item in items]  # Before the first call starts.
    if any(weight < 0 for weight in weights):
        raise ValueError(f"an IO call cannot move a negative number of bytes: {min(weights)}")
    if budget is None and any(weights):
        from .io_spans import mem_available_bytes
        from .source_prefetch import DEFAULT_HEADROOM_GB

        try:
            available = mem_available_bytes()
        except (OSError, RuntimeError):
            available = 0
        budget = max(available - int(DEFAULT_HEADROOM_GB * 1024**3), ENGINE.width * FILE_BLOCK_BYTES)
    limit = 4 * ENGINE.width if limit is None else min(limit, 4 * ENGINE.width)
    room, calls, held = Condition(), 0, 0

    def leave(weight):
        nonlocal calls, held
        with room:
            calls, held = calls - 1, held - weight
            room.notify()

    futures = []
    try:
        for item, weight in zip(items, weights):
            with room:
                room.wait_for(lambda: not calls or calls < limit and (budget is None or held + weight <= budget))
                calls, held = calls + 1, held + weight
            futures.append(ENGINE.submit(fn, item))
            futures[-1].add_done_callback(lambda _, weight=weight: leave(weight))
        wait(futures)
    finally:
        wait(futures)  # Also after a refused submission or an interrupt: the caller can now remove its files.
    for future in futures:
        if (error := future.exception()) is not None:  # ``result`` drops an exception that is false.
            raise error
    return [future.result() for future in futures]


def _write_hessian_collection(directory: Path, references: list[tuple[Path, str]]) -> Path:
    from tessera.hessian_capture import COLLECTION_SCHEMA, ReferenceHessians, capture_sha256_from_units
    from .tessera_reuse_authority import CANONICAL_CAPTURE

    ordered = sorted(((str(path.resolve()), digest) for path, digest in references), key=lambda item: item[0])
    provenance = None
    commitments = {}
    for path_str, expected_sha in ordered:
        require(Path(path_str).name.endswith(".references.json"),
                f"Hessian collection child must be a canonical .references.json: {path_str}")
        with ReferenceHessians(path_str, canonical_capture=CANONICAL_CAPTURE) as child:
            require(child.document_sha256 == expected_sha, f"Hessian collection child checksum differs: {path_str}")
            if provenance is None:
                provenance = child.provenance
            else:
                require(child.provenance == provenance, f"Hessian collection child calibration differs: {path_str}")
            child_units = child.committed_units()
            require(commitments.keys().isdisjoint(child_units), "Hessian collection children overlap on a unit")
            commitments.update(child_units)
    doc = {
        "schema": COLLECTION_SCHEMA,
        "references": [{"path": path_str, "sha256": digest} for path_str, digest in ordered],
        "units": sorted(commitments),
        "capture_sha256": capture_sha256_from_units(provenance, commitments),
    }
    dest = directory / "hessians.collection.references.json"
    dest.write_bytes(codec.encoded(doc))
    return dest


def cached_producer_flags(units, tree):
    """Exporter flags for cached units that an earlier Tessera wrote (#6184).

    Tessera hashes the package of that Tessera again, and refuses one that is not the one source seal of the units.
    """
    return "--cached-producer-package", str(tree / "tessera"), "--cached-producer-source-sha256", _producer_seal(units)


def _producer_seal(units):
    seals = {unit["identity"]["encoder_source_sha256"] for unit in units.values()}
    require(len(seals) == 1, "cached units have more than one producer source seal")
    return seals.pop()


def _cache_manifest(directory, source, units, tree, embedding):
    from tessera import cached_unit

    def manifest(records):
        return dict(schema=cached_unit.CACHE_SCHEMA, source=source, units=records)

    if tree is None:
        if embedding:
            require(_producer_seal(units) == cached_unit.encoder_source_sha256(), "cached producer differs from pinned Tessera")
        return manifest(units), ()
    if not embedding:
        return manifest(units), cached_producer_flags(units, tree)
    body = {name: unit for name, unit in units.items() if name != embedding}
    historical = _producer_seal(body)
    record = units[embedding]
    seal = record["identity"]["encoder_source_sha256"]
    if seal == historical:
        return manifest(units), cached_producer_flags(units, tree)
    require(seal == cached_unit.encoder_source_sha256(), "unknown embedding producer seal")

    def child(name, records, package, digest):
        # Each v1 child must name its original package, including the current producer.
        ref = write(directory, name, codec.encoded(manifest(records)))
        return dict(manifest=dict(path=str((directory / name).resolve()), sha256=ref["sha256"]),
                    producer_package=dict(path=str(package.resolve()), sha256=digest))

    children = [child("body.json", body, tree / "tessera", historical),
                child("embedding.json", {embedding: record}, Path(cached_unit.__file__).parent, seal)]
    return dict(schema=cached_unit.COMPOSED_CACHE_SCHEMA, source=source, children=children), ()


def _require_exporter_flags(command, env, required):
    import subprocess

    if not required:
        return
    help_text = subprocess.run([*command, "--help"], check=True, stdout=subprocess.PIPE, text=True, env=env).stdout
    flags = set(help_text.split())
    for flag, message in required:
        require(flag in flags, message)


def _export_hout(spec, base, catalog, hessian, key, *, require_canonical=False):
    """Authenticate the catalog's row weights against the Hessian that priced it."""
    from .pact_campaign_io import read_tensors
    from .pact_campaign_fisher import validate_diags

    # Body+MTP collections always open children as canonical ReferenceHessians, never legacy .pt payloads.
    if require_canonical:
        require(hessian.path.name.endswith(".references.json"),
                f"{key} requires a canonical .references.json Hessian reference")
    capture = {}
    if require_canonical or hessian.path.suffix != ".pt":
        reference = read_pin(base, {"path": str(hessian.path), "sha256": hessian.sha256})
        capture = read_pin(hessian.path.parent, reference["canonical_capture"])["identity"]
    require((key in spec) == (key in catalog) == ("hout_diag_sha256" in capture),
            f"{key} presence differs between export, catalog and Hessian capture")
    if key not in spec:
        return None
    ref = spec[key]
    require(isinstance(ref, dict) and isinstance(catalog[key], dict)
            and ref["sha256"] == catalog[key]["sha256"] == capture["hout_diag_sha256"],
            f"{key} differs between export, catalog and Hessian capture")
    diags = read_tensors(base, ref)
    validate_diags(diags, capture["units"])
    return diags


def export_arm(spec, base, output, *, cached_producer=None):
    """Adopt the exact scored wires in a normal Tessera checkpoint export.

    In a container the body is a read-only mount. On a host it is the
    ``body_view`` directory: its files must be the pinned mounts' inodes, and
    the source snapshot watches them through the end of the export.
    The exporter checks the cache manifest before it loads any producer.
    """
    import subprocess
    import sys
    from tessera.checkpoint_identity import source_identity
    import tessera
    from .tessera_reuse_authority import AUTHORITY_PATH
    from .pact_campaign_io import require_plan_serving_image, require_spark_host
    from .pact_campaign_plan import (
        embedding_placement, export_ldlq_sigma, output_head_tensor, require_export_damping, require_export_window_source,
        require_wire_damping, require_wire_window_source, wire_damping_policy, wire_window_policy,
    )
    from .pact_campaign_roles import tessera_supports_embed_placement, tessera_supports_mcw1_embedding
    from .pact_embedding import is_mcw1_format
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, require_pinned_tessera_runtime

    require(output.absolute() == output.resolve(), "export output must not contain a symlink or '..'")
    device = spec.get("device", "cpu")
    require(device in ("cpu", "cuda"), "device must be cpu or cuda")
    require((cached_producer is None) == (spec.get("cached_producer_commit") is None), "export-arm needs the checked tree of its cached producer")
    if device == "cuda":
        require_spark_host()  # Only a Spark export holds a GPU.
    plan = read_pin(base,spec["plan_inputs"])
    wire_damping_policy(plan, spec)  # an export request can echo the planned map, never another one
    window_policy = wire_window_policy(plan, spec)
    sigmas = export_ldlq_sigma(plan)
    emb = plan.get("embedding")
    wires = embedding_catalog(plan, spec, base) if "embedding_wire" in spec else None
    container = export_environment(plan, spec, upgrade=True)
    runtime_pin = load_tessera_serving_runtime_pin()
    require_pinned_tessera_runtime(runtime_pin)
    head = output_head_tensor(plan)
    if head or plan.get("environment"):
        require_plan_serving_image(plan, spec["image"])
    head_image = spec["image"] if head else None
    table = read_pin(base,spec["catalog"])
    require(table["plan_inputs"]["sha256"] == spec["plan_inputs"]["sha256"], "different shared wire catalog")
    require(table["source_files"]["sha256"] == spec["source_files"]["sha256"], "different catalog source")
    assignment = read_pin(base,spec["assignment"])
    embedding = None
    unified = resolve_unified_memory((plan, spec))
    fmt = selected_format(emb, assignment, unified) if emb else None
    placement = embedding_placement(emb, fmt, unified) if emb else None
    # Tessera d5fab080 has contract v89 but no C10, so it serves no declared placement.
    require(placement is None or tessera_supports_embed_placement(),
            "the pinned Tessera cannot serve a declared embed_tokens placement (Tessera C10)")
    require(not is_mcw1_format(fmt) or tessera_supports_mcw1_embedding(),
            "the pinned Tessera cannot export an MCW1 embed_tokens body (Tessera C11)")
    if emb and "formats" in emb:
        assignment.pop(emb["owner"])
        if not is_raw_embedding_format(fmt):
            if wires is None:
                wires = None, table["catalog"]
            else:
                cached = table["catalog"].get(fmt, {}).get(emb["owner"])
                require(cached and cached["blob_sha256"] == wires[1][fmt][emb["owner"]]["blob_sha256"],
                        "embedding wire differs from Stage 1")
    if wires and not is_raw_embedding_format(fmt):
        embedding = (*wires, {emb["owner"]: fmt})
    topology = read_pin(base,spec["topology"])
    for module, members in plan["fixed_members"].items():
        assignment.update(dict.fromkeys(members, topology["fixed_wire_manifest"][module]))
    mtp_plan = plan.get("mtp_plan")
    hessian = pin(base,spec["hessian_reference"])
    require(hessian.sha256 == table["hessian_reference"]["sha256"] == file_sha256hex(hessian.path), "different fit capture")
    hout = _export_hout(spec, base, table, hessian, "hout_diags", require_canonical=bool(mtp_plan))
    mtp_wires_bundle = None
    mtp_hessian = None
    if mtp_plan:
        require("mtp_wires" in spec and "mtp_hessian_reference" in spec,
                "export-arm with mtp_plan requires pinned mtp_wires and mtp_hessian_reference")
        mtp_root, mtp_shard = read_wire_receipt(plan, spec, base, "mtp_wires", "MTP", "mtp_hessian_reference")
        mtp_inputs = mtp_shard["inputs"]
        wire_damping_policy(plan, spec, mtp_inputs)
        wire_window_policy(plan, spec, mtp_inputs)
        require_wire_damping(plan, mtp_shard["catalog"])
        require_wire_window_source(plan, mtp_shard["catalog"])
        mtp_hessian = pin(base, spec["mtp_hessian_reference"])
        require(file_sha256hex(mtp_hessian.path) == mtp_hessian.sha256, "MTP fit Hessian reference differs from pin")
        mtp_hout = _export_hout(spec, base, mtp_inputs, mtp_hessian, "mtp_hout_diags", require_canonical=True)
        require((hout is None) == (mtp_hout is None), "weighted export requires both body and MTP hout_diags")
        if mtp_hout is not None:
            require(hout.keys().isdisjoint(mtp_hout), "body and MTP hout_diags overlap")
            hout.update(mtp_hout)
        mtp_wires_bundle = (mtp_root, mtp_shard["catalog"])
    else:
        require(not {"mtp_wires", "mtp_hessian_reference", "mtp_hout_diags"}.intersection(spec),
                "unexpected mtp_wires or mtp_hessian_reference without mtp_plan")
    plan_path = output / ("body-plan.json" if plan["shared_files"] else "plan.json")
    checkpoint = output / "checkpoint"
    cache_path = Path(spec["source_digest_cache"])
    source, source_config, source_id, snapshot, source_cache, proof = export_source(
        plan, spec, base, body=bool(plan["shared_files"]), container=container, verify_digests=False)
    fixed = plan["fixed_source_bytes"]
    keys = fixed.keys() - plan["shared_files"].get("weight_map", {}).keys()
    if is_raw_embedding_format(fmt):
        keys.add(emb["tensor"])
    tensors = source_id["tensors"]
    layout = _check_body_layout(source, proof) if proof else _tensor_layout(source, tensors, tensors)
    require(keys <= layout.keys(), "missing passthrough tensor")
    passthrough = {k: layout[k] for k in keys}
    require(all(row[2] == fixed[key] for key, row in passthrough.items() if key in fixed),
            "passthrough byte count differs from plan")
    if is_raw_embedding_format(fmt):
        require(passthrough[emb["tensor"]][:2] == ["BF16", emb["shape"]], "raw embedding layout differs from plan")
    exporter = [sys.executable, "-B", "-m", "tessera.export_serving"]
    imports = os.pathsep.join(str(Path(m.__file__).resolve().parents[1]) for m in (sys.modules[__package__], tessera))
    env = os.environ | {"TESSERA_GIT": runtime_pin.producer_commit, "PYTHONPATH": imports, "PYTHONDONTWRITEBYTECODE": "1"}
    required = []
    options = []
    if hout is not None:
        required.append(("--hout-diags", "weighted export requires Tessera export_serving --hout-diags"))
    if sigmas is not None:
        dense_sigma, routed_sigma = sigmas
        options.extend(("--ldlq-sigma", repr(dense_sigma)))
        if routed_sigma is not None:
            required.append(("--routed-ldlq-sigma", "export requires Tessera export_serving --routed-ldlq-sigma"))
            options.extend(("--routed-ldlq-sigma", repr(routed_sigma)))
    for key, value in window_policy.items():
        flag = "--" + key.replace("_", "-")
        required.append((flag, f"export requires Tessera export_serving {flag}"))
        token = value if isinstance(value, str) else repr(value)
        # Python 3.12 argparse treats a separate negative value in scientific notation as an option.
        options.extend((f"{flag}={token}",) if token.startswith("-") and "e" in token else (flag, token))
    _require_exporter_flags(exporter, env, required)
    with TemporaryDirectory(dir=output,prefix=".cache-") as tmp:
        directory = Path(tmp)
        catalogs = [(None, table["catalog"], assignment)]
        if mtp_wires_bundle is not None:
            mtp_assignments = {name: fmt for mod, fmt in mtp_plan["formats"].items() for name in mtp_plan["members"][mod]}
            catalogs.append((*mtp_wires_bundle, mtp_assignments))
        if embedding:
            catalogs.append(embedding)
        stored_blobs = {}
        units, staged = _stage_cached_units(directory, catalogs, stored_blobs=stored_blobs, verify_digests=False)
        hessian_arg = (_write_hessian_collection(directory, [(hessian.path, hessian.sha256),
                                                             (mtp_hessian.path, mtp_hessian.sha256)])
                       if mtp_hessian is not None else hessian.path)
        document, flags = _cache_manifest(directory, source_id, units, cached_producer, embedding and plan["embedding"]["owner"])
        manifest = write(directory, "manifest.json", codec.encoded(document))
        destination = directory / "part" if head_image else checkpoint
        cmd = [*exporter,str(source),str(destination),"--plan-json",str(plan_path),
               "--device",device,"--cached-units",str(directory/manifest["path"]),
               "--cached-units-sha256",manifest["sha256"],"--hessian",str(hessian_arg),
               "--producer-authority",str(AUTHORITY_PATH),"--source-digest-cache",str(cache_path)]
        if hout is not None:
            from safetensors.torch import save_file
            weights_path = directory / "hout_diags.safetensors"
            save_file(hout, str(weights_path))
            cmd.extend(("--hout-diags", str(weights_path)))
        cmd.extend(options)
        if head_image:
            cmd.extend(("--partition", "0/1", "--partition-runtime-image", head_image))
        if head_image or placement or is_mcw1_format(fmt):  # Tessera fits the lookup and its carries to these TP ranks.
            cmd.extend(("--fit-tp-size", str(plan["tensor_parallel"])))
        cmd.extend(flags)
        if ref := table["input_scales"]:
            scales = pin(base,ref)
            require(file_sha256hex(scales.path) == scales.sha256,"export input scales differ")
            cmd.extend(("--input-scales",str(scales.path)))
        subprocess.run(cmd, check=True, env=env)
        if head_image:
            from tessera.serving_parts import merge_serving_parts

            merge_serving_parts([destination], checkpoint, source, move=True, source_digest_cache=source_cache)
        each_on_io_pool(os.unlink, staged)  # rmtree removes the rest, and all of it after a failure
    config = campaign_json((checkpoint / "config.json").read_bytes())
    quantization = config.pop("quantization_config")
    require(codec.encoded(config) == codec.encoded(source_config),
            "export changed the source configuration")
    raw = (checkpoint / "tessera_serving_manifest.json").read_bytes()
    manifest = campaign_json(raw)
    require_export_damping(plan, manifest, spec)
    require_export_window_source(plan, manifest, spec)
    tables = authenticated_tables(checkpoint, manifest)
    validate_serving_targets(quantization, manifest["modules"], architectures=config.get("architectures"))
    if is_raw_embedding_format(fmt):
        require(emb["owner"] in quantization["ignore"] and emb["owner"] not in manifest["modules"],
                "raw embedding must be ignored by Tessera")
    # Tessera C10 records the planned placement of a raw lookup. Only a host lookup is pinned.
    require(quantization.get("embed_placement") == ({emb["owner"]: placement} if placement else None)
            and manifest.get("host_pinned_modules", {}) == (host_pinned_modules(
                emb["tensor"], emb["shape"], plan["tensor_parallel"]) if fmt == HOST_BF16_FORMAT else {}),
            "exported embedding placement differs from the assignment")
    snapshot.require_unchanged()
    shards = regular_shards(checkpoint)
    exported = source_identity(checkpoint)
    if tables:
        name = manifest["shared_alphabets"]["file"]
        shards.discard(name)
        if name in exported["files"]:
            require(INDEX not in exported["auxiliary_sha256"] and
                    exported["files"].pop(name) == manifest["shared_alphabets"]["sha256"],
                    "shared alphabets must be outside the loader index")
            exported["tensors"] = {k: v for k, v in exported["tensors"].items() if v != name}
    require(shards == exported["files"].keys(), "export shard inventory differs from the checkpoint index")
    sizes = {name: (checkpoint / name).lstat().st_size for name in shards}
    layout = _tensor_layout(checkpoint, exported["tensors"], exported["tensors"], sizes)
    index_sha = (codec.sha256(composed_index(layout, exported["tensors"], plan["shared_files"]))
                 if plan["shared_files"] else exported["auxiliary_sha256"].get(INDEX))
    require(all(layout.get(k) == v for k, v in passthrough.items()), "export changed a passthrough tensor")
    if "merged_from" in manifest:
        from .pact_campaign_plan import require_merged_partition
        require_merged_partition(manifest, exported["files"], require_digests=True)
    rank_frames = []
    if campaign_rank_count(plan, spec) > 1:
        from .pact_campaign_plan import deployed, merged_file_binding
        modules, _ = deployed(plan, topology, manifest, config=config, unified_memory=unified,
                              files=merged_file_binding(manifest, exported["files"], checkpoint))
        rank_frames = read_rank_frame_receipt(plan, modules, checkpoint, spec)
        require(len(rank_frames) == campaign_rank_count(plan), "incomplete producer rank frames")
    placement = dict(file_sizes=sizes, tensor_layout_sha256=codec.sha256(layout))
    if proof:
        placement.update(shared_sizes=proof["shared_sizes"], shared_layout_sha256=proof["shared_layout_sha256"])
    if plan.get("expert_parallel", 1) > 1:
        placement["parallelism"] = producer_parallelism(plan, rank_frames)
    write(output, "export_binding.json", codec.encoded(dict(plan_inputs_sha256=spec["plan_inputs"]["sha256"],
          source_files_sha256=table["source_files"]["sha256"], rank_frames=rank_frames, index_sha256=index_sha, **placement,
          **({"image": spec["image"]} if "image" in spec else {}), body_index_sha256=exported["auxiliary_sha256"].get(INDEX),
          manifest_sha256=bytes_sha256hex(raw),
          **(dict(stored_blobs=stored_blobs) if tables and stored_blobs else {}),
          **(dict(shared_alphabets=manifest["shared_alphabets"]) if tables else {}),
          **{k:exported[k] for k in ("config_sha256", "files", "tensors")})))
    write(output,"source_digest_receipt.json",codec.encoded(source_cache.receipt()))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=prepare_table_shards.__doc__)
    parser.add_argument("model")
    parser.add_argument("output")
    parser.add_argument("--file-backed-tables", nargs="+")
    print(codec.text(prepare_table_shards(**vars(parser.parse_args()))))
