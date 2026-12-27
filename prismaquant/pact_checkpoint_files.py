"""Check frozen PACT checkpoint tensors and native loader assets."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from ctypes import c_float
import os
from math import isfinite
from os import fstat
from stat import S_ISREG

from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex, is_sha256hex
from .model_structure_metadata import checkpoint_capabilities
from .pact_campaign_roles import modeled_roles_digest
from .pact_embedding import world_shards
from .pact_wire_catalog import wire_roles
from .source_read_plan import read_safetensors_header, tensor_span


require = Contract().require


def loader_json(raw):
    return strict_json_loads(raw, duplicate=lambda key: ValueError(f"duplicate field {key}"),
                             constant=lambda value: ValueError(f"invalid number {value}"))


def checked_tensor_header(path):
    from safetensors import SafetensorError, safe_open

    header, start, size = read_safetensors_header(path, loads=loader_json)
    # The native parser validates dtype, shape, and byte offsets without loading tensor data.
    try:
        with safe_open(path, framework="np") as source:
            require(set(source.keys()) == header.keys() - {"__metadata__"}, f"safetensors roster differs at {path}")
    except SafetensorError as exc:
        raise ValueError(f"invalid safetensors at {path}: {exc}") from exc
    return header, start, size


def pinned_shard_identities(path, digest, layout, copy=None):
    """Hash one shard in a single read; return its tensor identities when the bytes equal the pin and layout."""
    from .digests import IncrementalSha256, SafetensorsSpanDigests
    from .staged_manifest import open_regular

    with ExitStack() as stack:
        source = stack.enter_context(os.fdopen(open_regular(str(path)), "rb"))
        target = copy and stack.enter_context(copy.open("xb"))
        whole, spans, head = IncrementalSha256(), SafetensorsSpanDigests(fstat(source.fileno()).st_size), bytearray()
        while chunk := source.read(1 << 24):
            whole.update(chunk)
            spans.update(chunk)
            if target:
                target.write(chunk)
            if len(head) < 8 or len(head) < 8 + int.from_bytes(head[:8], "little") <= 100_000_008:
                head += chunk
    record = spans.record()
    require(whole.hexdigest() == digest and record, f"file identity differs for {path.name}")
    header = loader_json(bytes(head[8:8 + int.from_bytes(head[:8], "little")]))
    header.pop("__metadata__", None)
    require(header == layout, f"MTP source tensor layout differs at {path.name}")
    if copy:
        copy.chmod(0o444)
    return {name: [row["dtype"], row["shape"], record["tensor_sha256"][name]] for name, row in header.items()}


def tensor_parts(checkpoint, mapping, keys, headers):
    parts = {}
    for name in sorted(keys):
        path = str(checkpoint / mapping[name])
        if path not in headers:
            headers[path] = checked_tensor_header(path)
        header, start, size = headers[path]
        parts[name] = (header[name], tensor_span(header, start, size, path, name))
    return parts


def frame_identity(info, scales, *, modeled=False):
    digest = modeled_roles_digest if modeled else codec.sha256
    return dict(roles_sha256=digest(info["roles"]), operative_scales=scales)


def frame_price_identity(price):
    return {key: price[key] for key in ("roles_sha256", "operative_scales")}


def role_wire(module, role):
    """Return the checkpoint tensor that holds the frame of a role."""
    return role["wire"] if "source_layout" in module else module["source_module"] + ".wire_bytes"


def sidecar_frame_identity(module, digests):
    """Bind a frame that no operator measures: its roles, its container bytes and the digest of each of its wires."""
    return dict(frame_identity(module, None), container_bytes=module["container_bytes"],
                wire_digests={key: digests.get(key) for key in sorted({role_wire(module, role) for role in module["roles"]})})


def require_sidecar_frames(priced, sidecars, digests):
    """Refuse a served sidecar frame whose roles, container bytes or wire content differ from its Stage 2 price."""
    for name, info in sidecars.items():
        frame = dict(priced["frames"][f"{info['format']}/{name}"])
        frame.pop("lookup_resident", None)
        require(frame == sidecar_frame_identity(info, digests),
                f"served sidecar frame differs from priced wires at {name}")


def alphabet_record(manifest):
    """Read the two fields that bind the shared file to the checkpoint."""
    size = manifest.get("totals", {}).get("shared_alphabet_bytes", 0)
    require(type(size) is int, "invalid shared_alphabet_bytes")
    if "shared_alphabets" not in manifest:
        require(size == 0, "undeclared shared_alphabet_bytes")
        return {}
    raise ValueError("shared alphabet sidecars are retired")


def authenticated_tables(checkpoint, manifest=None, *, binding=None, freeze=None):
    alphabet_record(manifest or {})
    require(not (binding or {}).get("shared_alphabets"), "shared alphabet bindings are retired")
    return {}


class TableUse(dict):
    """Track the tables and grid resolutions for one module."""

    def __init__(self, tables):
        super().__init__(tables)
        self.used = set()
        self.grids = {}

    def get(self, key, default=None):
        self.used.add(key)
        return super().get(key, default)


def require_used_tables(tables, refs):
    require(tables.keys() == {key for keys in refs.values() for key in keys},
            "missing or unreferenced shared alphabet table")


def selected_sidecar(inventory, names):
    require(not inventory.get("alphabet_refs") and not inventory.get("alphabet_tables"),
            "shared alphabet inventories are retired")
    return b"", None


def sidecar_price(inventory, names):
    data, record = selected_sidecar(inventory, names)
    return dict(shared_alphabets=record, shared_alphabet_bytes=len(data)) if record else {}


def require_priced_alphabets(priced, modules, manifest, *, refs=None, digests=None):
    """Match each selected module with its captured or modeled table set."""
    labels = {name: f"{info['format']}/{name}" for name, info in modules.items()}
    expected = sidecar_price(priced, labels.values())
    require(alphabet_record(manifest) == expected, "checkpoint shared alphabets differ from prices")
    if expected:
        require(sum(info["container_bytes"] for info in modules.values()) + expected["shared_alphabet_bytes"]
                == manifest["totals"]["on_disk_bytes"], "checkpoint on_disk_bytes differ from prices")
    if refs is not None:
        require(refs == {m: keys for m, label in labels.items() if (keys := priced.get("alphabet_refs", {}).get(label))},
                "module shared alphabets differ from prices")
    if digests is not None:
        for label in labels.values():
            for key, digest in priced.get("stored_frames", {}).get(label, {}).items():
                require(digests.get(key) == digest, f"stored wire digest differs at {key}")
    return expected


def reconcile_wire_bytes(manifest, census):
    """Reconcile container bytes and the single shared file against the sealed export."""
    expected = alphabet_record(manifest)
    size = census.get("shared_alphabet_bytes", 0)
    require(type(size) is int and size == expected.get("shared_alphabet_bytes", 0)
            and ("shared_alphabets" in census) == bool(expected)
            and census.get("shared_alphabets") == expected.get("shared_alphabets"),
            "census shared_alphabets or shared_alphabet_bytes differ")
    wire = census["wire_container_bytes"]
    require(type(manifest["totals"].get("on_disk_bytes")) is int and all(type(n) is int and n > 0 for n in wire.values())
            and sum(wire.values()) + size == manifest["totals"]["on_disk_bytes"],
            "wire or resident totals differ from manifest on_disk_bytes")
    if expected:
        require(set(census["alphabet_refs"]) <= wire.keys()
                and sidecar_price(census, wire) == expected
                and census["alphabet_tables"].keys() == expected["shared_alphabets"]["tables"].keys(),
                "shared alphabet references differ from the export")
    else:
        require(not census.get("alphabet_refs") and not census.get("alphabet_tables"), "undeclared shared alphabets")
    return size


def _valid_stored_blob(pin):
    return (isinstance(pin, dict) and type(pin.get("stored_blob_bytes")) is int and pin["stored_blob_bytes"] > 0
            and is_sha256hex(pin.get("stored_blob_sha256")) and is_sha256hex(pin.get("shared_alphabet_sha256")))


def bind_stored_blob(pins, row):
    """Bind both representations by the standalone SHA-256 from a pinned producer catalog."""
    if "stored_blob_sha256" not in row:
        return
    digest = row["blob_sha256"]
    pin = {key: row.get(key) for key in ("stored_blob_bytes", "stored_blob_sha256", "shared_alphabet_sha256")}
    require(is_sha256hex(digest) and _valid_stored_blob(pin) and pins.setdefault(digest, pin) == pin,
            f"invalid or conflicting stored blob pin for {digest}")


def catalog_stored_blobs(catalog):
    pins = {}
    for units in catalog.values():
        for record in units.values():
            for row in wire_roles(record):
                bind_stored_blob(pins, row)
    return pins


def require_stored_blobs(binding, pins):
    stored = binding.get("stored_blobs", {})
    require(isinstance(stored, dict) and all(_valid_stored_blob(pin) and pin == pins.get(digest)
                                            for digest, pin in stored.items()),
            "export stored_blobs differ from the producer catalog")


def audit_wires(checkpoint, modules, *, complete=True, manifest=None, refs=None, tables=None, stored_blobs=None):
    raise ValueError("fused frame audit cannot verify PQX tensors")


def wire_census(checkpoint, modules, manifest, binding):
    raise ValueError("use the PQX runtime census for a PQX checkpoint")


def operative_frame_scales(name, info):
    from .activation_operators import resolve_activation_contract, requires_input_global_scale

    if info.get("structure") == "embedding_gather":
        return None
    if not requires_input_global_scale(resolve_activation_contract(info["family"], info.get("activation_contract"))):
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


def frame_module_identity(producer, runtime):
    require(isinstance(runtime, str) and runtime, "invalid vLLM runtime module")
    identity = {"runtime_module": runtime}
    if producer != runtime:
        identity["producer_module"] = producer
    return identity


def require_fixed_source_bytes(expected, actual):
    require(all(type(size) is int and size >= 0 for size in expected.values()), "invalid fixed source byte count")
    if actual != expected:
        changed = sorted(name for name in expected.keys() | actual.keys() if expected.get(name) != actual.get(name))
        raise ValueError(f"fixed source tensor roster or byte count differs at {', '.join(changed[:8])}")


def require_fixed_source_identity(expected, actual):
    for name, identity in actual.items():
        require(expected.get(name) == identity, f"fixed source tensor dtype, shape or content differs at {name}")


def _native_config(config):
    from copy import deepcopy
    from transformers import AutoConfig

    require(not config.get("auto_map"), "model config declares remote code")
    fields = deepcopy(config)
    return AutoConfig.for_model(fields.pop("model_type", None), **fields)


def _native_class(root, assets, filename, field):
    import transformers
    require(filename in assets, f"missing required loader asset {filename}")
    doc = loader_json((root / filename).read_bytes())
    require(isinstance(doc, dict) and isinstance(doc.get(field), str) and doc[field].strip(),
            f"invalid {field} in {filename}")
    require(not doc.get("auto_map"), f"{filename} declares remote code")
    cls = getattr(transformers, doc[field], None)
    require(isinstance(cls, type) and cls.__module__.startswith("transformers."),
            f"unknown native {field} in {filename}: {doc[field]}")
    return cls


def _validate_tokenizer(root, assets, config, rows):
    """Check every text ID against the smallest verified vocabulary matrix."""
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    require("tokenizer.json" in assets, "missing required loader asset tokenizer.json")
    tokenizer_class = _native_class(root, assets, "tokenizer_config.json", "tokenizer_class")
    try:
        raw_tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    except Exception as exc:
        raise ValueError(f"invalid tokenizer.json: {exc}") from exc
    require(raw_tokenizer.get_vocab_size() > 0, "empty tokenizer.json vocabulary")

    try:
        tokenizer = AutoTokenizer.from_pretrained(root, config=_native_config(config),
                                                  local_files_only=True, trust_remote_code=False)
    except Exception as exc:
        raise ValueError(f"native config or tokenizer failed to load: {exc}") from exc
    require(isinstance(tokenizer, tokenizer_class), "tokenizer did not load its declared native class")
    try:
        tokens = tokenizer.encode("Hello")
    except Exception as exc:
        raise ValueError(f"tokenizer failed to encode Hello: {exc}") from exc
    require(isinstance(tokens, list) and tokens, "tokenizer failed to encode Hello into tokens")
    text = config.get("text_config", config)
    vocab = text.get("vocab_size", config.get("vocab_size"))
    if vocab is not None:
        require(type(vocab) is int and vocab > 0, "invalid text vocab_size")
        rows = min(rows, vocab)
    ids = set(raw_tokenizer.get_vocab().values())
    ids.update(tokenizer.get_vocab().values())
    ids.update(tokenizer.get_added_vocab().values())
    special = set(tokenizer.all_special_ids)
    special.update(i for i, token in tokenizer.added_tokens_decoder.items() if token.special)
    ids.update(special)
    # A processor can replace a declared modality marker before the embedding lookup.
    for modality, component in (("image", "vision"), ("video", "vision"), ("audio", "audio")):
        if config.get(f"{component}_config") is not None:
            for suffix in ("id", "index"):
                field = f"{modality}_token_{suffix}"
                placeholder = config.get(field, text.get(field))
                if type(placeholder) is int and placeholder in special:
                    ids.discard(placeholder)
    ids.update(tokens)
    for key in ("bos", "eos", "pad", "unk", "sep", "cls", "mask", "decoder_start"):
        field = f"{key}_token_id"
        for value in (config.get(field), text.get(field), getattr(tokenizer, field, None)):
            if value is not None:
                ids.update(value if isinstance(value, list) else [value])
    require(all(type(i) is int and i >= 0 for i in ids), "invalid text token ID")
    highest = max(ids)
    require(highest < rows, f"text token ID {highest} exceeds {rows} usable vocabulary rows")
    _render_chat(tokenizer, [{"role": "user", "content": "Hello"}])


def validate_loader_assets(root, assets, config):
    """Check the processor after the shard pass checks the tokenizer against the weights."""
    spec = checkpoint_capabilities(config)
    if "vision_config" in config and spec.loader_assets.require_native_processor:
        from transformers import AutoProcessor
        from transformers.image_processing_base import ImageProcessingMixin
        from transformers.processing_utils import ProcessorMixin

        _native_class(root, assets, "preprocessor_config.json", "image_processor_type")
        processor_class = _native_class(root, assets, "processor_config.json", "processor_class")
        if spec.loader_assets.require_video_preprocessor or "video_preprocessor_config.json" in assets:
            _native_class(root, assets, "video_preprocessor_config.json", "video_processor_type")
        try:
            processor = AutoProcessor.from_pretrained(root, config=_native_config(config),
                                                      local_files_only=True, trust_remote_code=False)
        except Exception as exc:
            raise ValueError(f"native processor failed to load: {exc}") from exc
        require(isinstance(processor, processor_class), "processor did not load its declared native class")
        require(isinstance(processor, ProcessorMixin)
                and isinstance(getattr(processor, "image_processor", None), ImageProcessingMixin),
                "vision processor needs an image_processor")
        _render_chat(processor, [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}])


def _render_chat(loader, messages):
    from transformers.utils.chat_template_utils import _compile_jinja_template

    templates = loader.chat_template
    variants = templates.values() if isinstance(templates, dict) else (templates,)
    require(templates, "missing chat template")
    try:
        for template in variants:
            _compile_jinja_template(template)
        prompt = loader.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception as exc:
        raise ValueError(f"invalid chat template: {exc}") from exc
    require(isinstance(prompt, str) and prompt.strip(), "chat template generated an empty prompt")


def freeze_file(source, destination, digest, size=None):
    """Copy one stream into private package storage and verify the written bytes."""
    from . import io_rs

    io_rs.library()  # Resolve before creating the destination.
    with source.open("rb") as src, destination.open("xb") as dst:
        observed = fstat(src.fileno())
        require(S_ISREG(observed.st_mode), f"expected a regular file at {source}")
        count = observed.st_size
        require((size is None or size == count)
                and io_rs.copy_hash(src.fileno(), dst.fileno(), 0, count) == digest
                and fstat(src.fileno()).st_size == count, f"file identity differs for {source.name}")
    destination.chmod(0o444)
    return dict(bytes=count, sha256=digest)


class HubFiles:
    """Pin the catalog branch once. Download uncached weights directly into private staging."""

    def __init__(self, repo, report):
        import re
        from huggingface_hub import HfApi

        self.api, self.repo, self.report = HfApi(), repo, report
        info = self.api.model_info(repo, revision="catalog", files_metadata=True)
        require(re.fullmatch("[0-9a-f]{40}", info.sha or ""), "Hub catalog needs an immutable commit")
        self.revision = info.sha
        self.sizes = {s.rfilename: s.size for s in info.siblings}
        self.cached = {}

    def estimate(self, files, *, output=None):
        from huggingface_hub import try_to_load_from_cache
        from pathlib import Path

        self.cached, self.links = {}, set()
        download = disk = 0
        for name, record in files.items():
            size = record["bytes"]
            require(type(size) is int and size > 0 and self.sizes.get(name) == size, f"Hub file size differs for {name}")
            path = try_to_load_from_cache(self.repo, name, revision=self.revision)
            if isinstance(path, str):
                source = self.cached[name] = Path(path).resolve(strict=True)
                stat = source.stat()
                require(S_ISREG(stat.st_mode) and stat.st_size == size, f"file identity differs for {name}")
                if output and not stat.st_mode & 0o222 and stat.st_dev == output.stat().st_dev:
                    self.links.add(name)
                    continue
            else:
                download += size
            disk += size
        return download, disk

    def __call__(self, name):
        size, _ = self.estimate({name: {"bytes": self.sizes[name]}})
        self.report(name, size, size)
        return self.cached.get(name) or self.api.hf_hub_download(self.repo, name, revision=self.revision)

    @contextmanager
    def resume(self, files, choice, output, stage):
        from fcntl import LOCK_EX, LOCK_NB, flock
        from .io_engine import ordered_io_windows

        key = codec.sha256([self.repo, self.revision, choice])
        root = output.parent / f".{output.name}.prismaquant-pull-{key}"
        root.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            flock(fd, LOCK_EX | LOCK_NB)
            info = fstat(fd)
            require(os.path.samestat(root.lstat(), info) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
                    "invalid Hub resume directory")
            existing = set(os.listdir(fd))
            require(existing <= files.keys(), "unexpected file in Hub resume directory")

            def reuse(name):
                source = root / name
                info = source.lstat()
                require(S_ISREG(info.st_mode), f"invalid Hub resume file {name}")
                if info.st_size != files[name]["bytes"] or file_sha256hex(source) != files[name]["sha256"]:
                    source.unlink()
                    return False
                (stage / name).hardlink_to(source)
                return True

            windows = ordered_io_windows(existing, lambda pool, n: pool.submit(reuse, n).result, workers=4)
            for name in [name for name, valid in windows if valid]:  # every reader of ``files`` has finished
                del files[name]
            yield root
            for name in existing | files.keys():
                os.unlink(name, dir_fd=fd)
            root.rmdir()
        finally:
            os.close(fd)

    def stage(self, files, output, resume):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .io_engine import ordered_io_windows

        def transfer(name):
            record, dest = files[name], output / name
            if name in self.cached and name not in self.links:
                freeze_file(self.cached[name], dest, record["sha256"], record["bytes"])
            else:
                if name in self.links:
                    dest.hardlink_to(self.cached[name])
                else:
                    path = Path(self.api.hf_hub_download(self.repo, name, revision=self.revision, local_dir=str(scratch_root)))
                    require(not path.is_symlink() and path.resolve() == scratch_root / name, f"unexpected Hub path for {name}")
                    path.rename(dest)
                    dest.chmod(0o444)
                require(S_ISREG(dest.lstat().st_mode) and dest.stat().st_size == record["bytes"]
                        and file_sha256hex(dest) == record["sha256"], f"file identity differs for {name}")
            (resume / name).hardlink_to(dest)

        with TemporaryDirectory(dir=output) as scratch:
            scratch_root = Path(scratch).resolve()
            for _ in ordered_io_windows(files, lambda pool, name: pool.submit(transfer, name).result, workers=4):
                pass


def host_bytes_by_world_rank(pinned, degree):
    """Host RAM of the pinned lookups at each world rank: one TP-sharded copy in each EP group.

    The checkpoint holds one copy; each EP group pins its own."""
    tp_host = [sum(ranks) for ranks in zip(*(row["host_resident_bytes_by_rank"] for row in pinned.values()))]
    return list(world_shards(tp_host, degree)) if pinned else []


def parallel_rank_count(parallelism, *, routed=True):
    """Dense operator fixtures without an explicit world count only TP workers."""
    require({"tp_size"} <= parallelism.keys() <= {"tp_size", "ep_size", "world_size"}
            and all(type(n) is int and n > 0 for n in parallelism.values()), "invalid catalog parallelism")
    tp = parallelism["tp_size"]
    world = tp * parallelism.get("ep_size", 1)
    require(parallelism.get("world_size", world) == world, "catalog world_size differs from tp_size * ep_size")
    return world if routed or tp == 1 or "world_size" in parallelism else tp
