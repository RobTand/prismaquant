"""Check frozen PACT checkpoint tensors and native loader assets."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from ctypes import c_float
import os
from math import isfinite
from os import fstat
from stat import S_ISREG
from struct import unpack

from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_range_sha256hex, file_sha256hex, is_sha256hex
from .model_structure_metadata import checkpoint_capabilities
from .pact_campaign_roles import (
    MCW1_FAMILY, block_format_key, mixed_representative, censused_embedding_owner, censused_head_owner, mcw1_module_format,
    modeled_roles_digest, module_role_formats, role_expert_metadata, is_embedding_weight, optional_component,
    require_distinct_block_owners, routed_rungs, tie_word_embeddings_flags, tessera_supports_embed_placement,
    WINDOW_POLICY_KEYS, tessera_supports_mcw1_embedding, tier_admits, validate_serving_targets,
)
from .pact_embedding import (
    HOST_BF16_FORMAT, RAW_EMBEDDING_FORMATS, host_pinned_record, lookup_bytes, mcw1_unit_rank_bytes, module_carry_bytes,
    parse_mcw1_format, world_shards,
)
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


_MCW1_FRAME_FIELDS = ("carry_blob_bytes_by_rank", "resident_bytes_by_rank", "resident_bytes_resident_mode")


def frame_identity(info, scales, *, modeled=False):
    """An MCW1 frame also binds its encoded carries and the rank bytes that they decide (Tessera C11)."""
    digest = modeled_roles_digest if modeled else codec.sha256
    mcw1 = {} if info.get("family") != MCW1_FAMILY else dict(zip(_MCW1_FRAME_FIELDS, (
        module_carry_bytes(info), info.get("resident_bytes_by_rank"), info.get("resident_bytes_resident_mode"))))
    return dict(roles_sha256=digest(info["roles"]), operative_scales=scales, **mcw1)


def frame_price_identity(price):
    mcw1 = _MCW1_FRAME_FIELDS if "carry_blob_bytes_by_rank" in price else ()  # only an MCW1 price binds carries
    return {key: price[key] for key in ("roles_sha256", "operative_scales", *mcw1)}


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
    from tessera.shared_alphabet import SIDECAR_NAME
    record = manifest["shared_alphabets"]
    require(isinstance(record, dict) and record.keys() == {"file", "sha256", "tables"} and record["file"] == SIDECAR_NAME
            and is_sha256hex(record["sha256"]) and size > 0 and record["tables"], "invalid shared_alphabets record")
    return dict(shared_alphabets=record, shared_alphabet_bytes=size)


def authenticated_tables(checkpoint, manifest=None, *, binding=None, freeze=None):
    """Read the one regular file whose bytes the export pins. Never include it in the loader index."""
    from safetensors import SafetensorError
    from tessera.errors import TesseraError
    from tessera.shared_alphabet import SIDECAR_NAME, parse_shared_tables, sidecar_bytes

    if manifest is None:
        path = checkpoint / "tessera_serving_manifest.json"
        manifest = loader_json(path.read_bytes()) if path.exists() else {}
    evidence = alphabet_record(manifest)
    record = evidence.get("shared_alphabets")
    if binding is not None:
        require(binding.get("shared_alphabets") == record, "export binding differs from shared_alphabets")
    try:
        raw = sidecar_bytes(checkpoint / SIDECAR_NAME)
        if not evidence:
            require(raw is None, f"undeclared {SIDECAR_NAME}")
            return {}
        require(raw and len(raw) == evidence["shared_alphabet_bytes"] and bytes_sha256hex(raw) == record.get("sha256"),
                f"missing or different {SIDECAR_NAME}")
        tables = parse_shared_tables(raw, checkpoint)
    except (TesseraError, SafetensorError) as exc:
        raise ValueError(f"invalid {SIDECAR_NAME}: {exc}") from exc
    require(codec.encoded(record["tables"]) == codec.encoded({k: len(v) for k, v in tables.items()}),
            "shared_alphabets table roster or lengths differ")
    if freeze is not None:
        with (freeze / SIDECAR_NAME).open("xb") as handle:
            handle.write(raw)
    return tables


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


def alphabet_inventory(tables, refs):
    """Store a single copy per digest so replay can serialize any selected subset with Tessera."""
    from base64 import b64encode

    require_used_tables(tables, refs)
    return dict(alphabet_tables={k: b64encode(v).decode("ascii") for k, v in tables.items()},
                alphabet_refs=refs) if tables else {}


def selected_sidecar(inventory, names):
    from base64 import b64decode
    from tessera.shared_alphabet import checkpoint_sidecar

    refs = inventory.get("alphabet_refs", {})
    keys = {k for name in names for k in refs.get(name, ())}
    return checkpoint_sidecar({k: b64decode(inventory["alphabet_tables"][k], validate=True) for k in keys})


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


def _verify_shared_blob(blob, pin, tables, error):
    from tessera.container import SHARED_ALPHABET_SCHEMA_MINORS, parse_head
    from tessera.shared_alphabet import verify_table
    from tessera.unit_codec import window_table_bytes

    require(_valid_stored_blob(pin), error)
    head = parse_head(blob)
    manifest = head.manifest
    digest = manifest.shared_alphabet_sha256
    require(head.schema_minor in SHARED_ALPHABET_SCHEMA_MINORS and digest is not None
            and digest.hex() == pin["shared_alphabet_sha256"]
            and head.region_bytes == max(t.exact_bytes for t in manifest.terminals)
            and head.region_offset + head.region_bytes == len(blob) == pin["stored_blob_bytes"]
            and bytes_sha256hex(blob) == pin["stored_blob_sha256"], error)
    verify_table(digest, tables, window_table_bytes(manifest, tables.grids if isinstance(tables, TableUse) else None))


def _checked_members(data, module, ordered, tables, error, *, pinned, stored_blobs):
    """Verify the frame. Yield standalone bytes only for members that need restoration."""
    from tessera.errors import TesseraError
    from tessera.fused_frame import parse_fused
    from tessera.shared_alphabet import hydrate_shared_alphabet
    from tessera.unit_codec import window_table_bytes

    require(stored_blobs is None or isinstance(stored_blobs, dict), error)
    direct = (pinned or module.get("structure") == "embedding_gather") and all(
        "cached_blob_sha256" not in role for role in ordered)
    try:
        members = parse_fused(data)
        require(len(members) == len(ordered), error)
        for member, role in zip(members, ordered, strict=True):
            size = len(data) if "source_layout" in module else len(member.blob)
            require((member.name, member.rows) == (role["role"], role["rows"])
                    and ("blob_bytes" not in role or role["blob_bytes"] == size), error)
            cached = role.get("cached_blob_sha256")
            if stored_blobs and is_sha256hex(cached) and cached in stored_blobs:
                require(role.get("blob_bytes") == size, error)
                _verify_shared_blob(member.blob, stored_blobs[cached], tables, error)
                continue
            mcw1 = module.get("family") == MCW1_FAMILY  # an E8 lookup body has no shared alphabet
            if mcw1:
                _require_mcw1_member(module, member.blob, error)
            blob = member.blob if mcw1 else hydrate_shared_alphabet(member.blob, tables, window_table_bytes)
            if direct or blob is not member.blob or mcw1:
                require(role.get("blob_bytes") == size, error)
            if not direct:
                require(bytes_sha256hex(blob) == cached, error)
            yield blob
    except TesseraError as exc:
        raise ValueError(f"{error}: {exc}") from exc


def restored_members(data, module, ordered, tables, error, *, pinned=False):
    """Rank slicing needs every standalone member, including its original table."""
    return _checked_members(data, module, ordered, tables, error, pinned=pinned, stored_blobs=None)


def _verify_frame(data, module, ordered, tables, error, stored_blobs, *, pinned=False):
    for _ in _checked_members(data, module, ordered, tables, error, pinned=pinned, stored_blobs=stored_blobs):
        pass


def audit_wires(checkpoint, modules, *, complete=True, manifest=None, refs=None, tables=None, stored_blobs=None):
    """Verify exported frames. A full pass also proves that every table has a consumer."""
    from safetensors import safe_open
    from tessera.shared_alphabet import SIDECAR_NAME

    if tables is None:
        tables = authenticated_tables(checkpoint, manifest)
    expected, owners = defaultdict(list), {}
    usage = {name: TableUse(tables) for name in modules}
    for name, info in modules.items():
        for role in info["roles"]:
            key = role_wire(info, role)
            require(owners.setdefault(key, name) == name, f"duplicate wire owner {key}")
            expected[key].append(role)
    digests, sizes = {}, defaultdict(int)
    for shard in sorted(checkpoint.glob("*.safetensors")):
        if shard.name == SIDECAR_NAME:
            continue
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key not in expected:
                    require(not complete or not key.endswith((".wire", ".wire_bytes")), f"undeclared exported wire {key}")
                    continue
                data = f.get_tensor(key).numpy().tobytes()
                name = owners[key]
                require(key not in digests, f"duplicate exported frame {key}")
                _verify_frame(data, modules[name], expected[key], usage[name],
                              f"invalid exported frame {key} differs from priced wires", stored_blobs)
                digests[key] = bytes_sha256hex(data)
                sizes[name] += len(data)
    require(digests.keys() == expected.keys() and sizes == {k: v["container_bytes"] for k, v in modules.items()},
            "exported wire or container roster differs")
    used = {k: sorted(v.used) for k, v in usage.items() if v.used}
    if complete:
        require_used_tables(tables, used)
    if refs is not None:
        refs.update(used)
    return digests


def wire_census(checkpoint, modules, manifest, binding):
    tables = authenticated_tables(checkpoint, manifest, binding=binding)
    refs = {}
    digests = audit_wires(checkpoint, modules, tables=tables, refs=refs,
                          stored_blobs=binding.get("stored_blobs") if tables else None)
    census = dict(wire_container_bytes={name: info["container_bytes"] for name, info in modules.items()},
                  wire_digests=digests, **alphabet_record(manifest), **alphabet_inventory(tables, refs))
    reconcile_wire_bytes(manifest, census)
    return census


def operative_frame_scales(name, info):
    from tessera.metadata import module_activation_contract, requires_input_global_scale

    if info.get("structure") == "embedding_gather":
        return None
    if not requires_input_global_scale(module_activation_contract(info["family"], info, name)):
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


def verified_module_tensors(name, module, group, checkpoint, mapped, remainder, headers, *, head, tables,
                            pinned_wires=None, stored=None, stored_blobs=None):
    from tessera.metadata import module_activation_contract, requires_input_global_scale
    from tessera.serving.scheme import validate_tessera_scheme

    require(group["format"] == "TESSERA" and group["targets"] == [name], f"invalid config group at {name}")
    scheme = group["scheme"]
    mcw1 = module.get("family") == MCW1_FAMILY
    if mcw1:
        if tessera_supports_mcw1_embedding():
            validate_tessera_scheme(scheme, name, lm_head=head)
        _require_mcw1_scheme(name, module, scheme, head)
        operator = "bf16_unquantized"
    else:
        declared = validate_tessera_scheme(scheme, name, lm_head=head)
        operator = module_activation_contract(module["family"], module, name)
        require(declared["family"] == module["family"] and declared["activation_contract"] == operator
                and declared["structure"] == module.get("structure", "dense"),
                f"scheme lane or structure differs from manifest at {name}")
    embedding = module.get("structure") == "embedding_gather"
    static = not embedding and requires_input_global_scale(operator)
    routed = module.get("structure") == "routed_moe"
    if routed:
        _verify_expert_rates(name, module, declared)
    elif not mcw1:
        require(codec.encoded(module["q256"]) == codec.encoded(declared["q256"])
                and declared["role_q256"] == [role["q256"] for role in module["roles"]]
                and declared["roles"] == [(role["role"], role["rows"]) for role in module["roles"]]
                and all(role["cols"] == declared["columns"] for role in module["roles"])
                and declared["wire_bytes"] == module["container_bytes"],
                f"dense scheme differs from manifest at {name}")
    roles = {row["wire"]: [row] for row in module["roles"]} if routed else {name + ".wire_bytes": module["roles"]}
    require(not routed or len(roles) == len(module["roles"]), f"duplicate wire in routed module {name}")
    scales = {}
    for wire, ordered in roles.items():
        row = ordered[0] if routed else module
        scale = (wire.removesuffix(".wire") + ".input_global_scale" if routed else name + ".trellis_input_global_scale")
        require(static == ("input_global_scale" in row) == (scale in remainder),
                f"input_global_scale differs from activation contract at {wire}")
        if static:
            scales[scale] = row
    tensors = roles.keys() | scales.keys()
    require(tensors <= remainder, f"missing wire or scale tensors at {name}")
    parts = tensor_parts(checkpoint, mapped, tensors, headers)
    count, strides = 0, {}
    for wire, ordered in roles.items():
        record, (path, start, end) = parts[wire]
        require(record["dtype"] == "U8" and record["shape"] == [end - start],
                f"invalid wire frame tensor {wire}")
        with open(path, "rb") as source:
            source.seek(start)
            data = source.read(end - start)
        if stored is not None or pinned_wires is not None:
            data_digest = bytes_sha256hex(data)
        if stored is not None:
            require(data_digest == stored.get(wire), f"stored wire digest differs at {wire}")
        if pinned_wires is not None:
            require(data_digest == pinned_wires[wire], f"wire content differs at {wire}")
        require(len(data) == end - start, f"short wire frame at {wire}")
        _verify_frame(data, module, ordered, tables, f"wire frame differs from priced roles at {wire}",
                      stored_blobs, pinned=pinned_wires is not None)
        if routed:
            key = ordered[0]["group"]
            strides[key] = max(strides.get(key, 0), len(data))
        count += len(data)
    require(count == module["container_bytes"], f"wire frame size differs at {name}")
    if routed:
        require(strides == {key: row["wire_stride"] for key, row in declared["groups"].items()},
                f"routed wire_stride differs from the maximum wire length at {name}")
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
    return parts


def _require_mcw1_scheme(name, module, scheme, head):
    """An MCW1 lookup scheme states the manifest body; scale knobs live on the manifest/role only (Tessera C11)."""
    spec = parse_mcw1_format(mcw1_module_format(module))
    expected = dict(family=MCW1_FAMILY, structure="embedding_gather", body="MCW1", kind=spec.kind, k_hot=spec.k_hot,
                    k_cold=spec.k_cold, split_row=spec.split_row, rows=module["rows"], columns=module["cols"],
                    roles=[["embed_tokens", module["rows"]]], wire_bytes=module["container_bytes"], tp_axis="column")
    extra = set(scheme) - set(expected) - {"source_target"} - (
        {"activation_contract"} if scheme.get("activation_contract") == "bf16_unquantized" else set())
    require(not head and module.get("tp_axis") == "column" and not extra
            and {k: scheme.get(k) for k in expected} == expected,
            f"MCW1 scheme differs from manifest at {name}")


def _require_mcw1_member(module, blob, error):
    """The encoded unit states its rows, bands and tile headers; each rank's carries and bytes are the manifest's."""
    fmt = mcw1_module_format(module)
    spec, ranks, shape = parse_mcw1_format(fmt), module.get("resident_bytes_by_rank"), [module["rows"], module["cols"]]
    require(isinstance(ranks, list) and ranks, error)
    fields, carry = mcw1_unit_rank_bytes(blob, len(ranks))
    require(fields == dict(rows=shape[0], cols=shape[1], kind=spec.kind, k_hot=spec.k_hot, k_cold=spec.k_cold,
                           split_row=spec.split_row) and carry == module_carry_bytes(module)
            and ranks == lookup_bytes(fmt, shape, len(ranks), carry_blob_bytes_by_rank=carry)
            and [module.get("resident_bytes_resident_mode")] == lookup_bytes(fmt, shape, 1, carry_blob_bytes_by_rank=[sum(carry)]),
            error)


def verify_manifest_formats(filename, row, expected, mixed_formats, config):
    if expected in RAW_EMBEDDING_FORMATS:
        require(not row["modules"] and not row["groups"] and len(row["tensors"]) == 1
                and is_embedding_weight(row["tensors"][0], config) and row["passthrough_bytes"] == row["payload_bytes"]
                and ("host_pinned" in row) == (expected == HOST_BF16_FORMAT)
                and row.get("embed_placement") in ((None, "device") if expected == "BF16" else (None,)),
                "invalid raw embedding shard")
        ties = tie_word_embeddings_flags(config)
        require(expected != HOST_BF16_FORMAT or ties and all(tie is False for tie in ties),
                "BF16_HOST requires tie_word_embeddings explicitly false")
        return {}
    require(bool(row["modules"]) == (expected is not None), f"frame roster differs in shard {filename}")
    if expected is None:
        return {}
    ties = tie_word_embeddings_flags(config)  # an MCW1 lookup needs an explicitly untied head (WIRE.md D6)
    require(not str(expected).startswith(MCW1_FAMILY) or ties and all(tie is False for tie in ties),
            "an MCW1 lookup requires tie_word_embeddings explicitly false")
    (name, module), = row["modules"].items()
    tensors = {role["tensor"] for role in module["roles"]}
    mixed = expected in mixed_formats
    units = row["role_units"] if mixed else {tensor: tensor.removesuffix(".weight") for tensor in tensors}
    require(units.keys() == tensors and len(set(units.values())) == len(tensors),
            f"role unit roster differs in shard {filename}")
    candidates = row.get("role_formats", {}).values() if mixed else (expected,)
    formats, _ = module_role_formats(module, units, candidates=candidates)
    require(block_format_key(formats) == expected and row.get("role_formats", formats) == formats
            and (not mixed or mixed_representative(formats.values()) == mixed_formats[expected]),
            f"frame format differs in shard {filename}")
    return dict(role_formats_sha256=expected, role_units=units) if mixed else {}


def _verify_expert_rates(name, module, declared):
    from tessera.metadata import ROUTES, routed_native_library
    from .activation_operators import family_default_scale_group_k, grid_family

    family = grid_family(ROUTES[module["family"]]["grids"][0])
    matrix = routed_rungs((r["expert"], r["role"], r["q256"]) for r in module["roles"])
    rates = {"w13": [row[:2] for row in matrix], "w2": [row[2:] for row in matrix]}
    metadata = role_expert_metadata(module["roles"], family=family, target=name,
                                    default_k=module.get("scale_group_k", family_default_scale_group_k(family)),
                                    declared=any("scale_group_k" in c for c in module["expert_classes"]))
    ids = metadata["expert_ids"]
    slots = {expert: slot for slot, expert in enumerate(ids)}
    require(all(codec.encoded(module[key]) == codec.encoded(value) == codec.encoded(declared[key])
                for key, value in metadata.items())
            and type(module["experts"]) is int and declared["experts"] == module["experts"] == len(ids)
            and declared["source_layout"] == module["source_layout"]
            and declared["native_library"] == routed_native_library(module["family"], module, name),
            f"routed expert classes or layout differ at {name}")
    for group, rows in rates.items():
        geometry = declared["groups"][group]
        require(geometry.get("expert_role_q256", [geometry["role_q256"]] * len(ids)) ==
                [list(rows[e]) for e in ids], f"routed group rates differ at {name}/{group}")
    for role in module["roles"]:
        stack, expert, leaf = role["tensor"].removesuffix(".weight").rsplit(".", 2)
        storage = slots[role["expert"]]
        group = "w2" if role["role"] == "down_proj" else "w13"
        geometry = declared["groups"][group]
        require(stack == name and expert == str(role["expert"]) and role["storage_expert"] == storage
                and role["wire"] == f"{name}.{storage}.{leaf}.wire"
                and role["group"] == group and (role["role"], role["rows"]) in geometry["roles"]
                and role["cols"] == geometry["columns"],
                f"routed expert wire differs from the storage map at {name}")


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


def verify_catalog_shards(root, recipe, catalog, *, stored_blobs=None):
    from .model_profiles import profile_from_config

    config = recipe["config"]
    profile = profile_from_config(config)
    head_names = profile.output_head_names()
    owners = recipe["block_owners"]
    require_distinct_block_owners(owners)
    fixed_blocks = recipe["fixed_blocks"]
    require(fixed_blocks.keys() == catalog.fixed_formats.keys(), "fixed block owner roster differs")
    blocks = {catalog.names[shard]: block for block, menu in catalog.table["blocks"].items()
              for _, shard, *_ in menu}
    require(blocks.keys().isdisjoint(fixed_blocks) and len(set(fixed_blocks.values())) == len(fixed_blocks)
            and set(blocks.values()).isdisjoint(fixed_blocks.values()), "frame block owner roster overlaps")
    blocks.update(fixed_blocks)
    require(owners.keys() == set(blocks.values()), "producer or runtime module mapping differs from the block roster")
    fixed_source = recipe["fixed_source"]
    require(codec.sha256(fixed_source) == catalog.index["fixed_source_sha256"], "fixed source inventory differs from the plan")
    ple = fixed_source["ple_weight_map"]
    components = {shard: key for key, row in catalog.components.items() for shard in row["shards"]}
    passthrough, offloaded, identities = {}, {}, {}
    embeddings, heads = [], []
    frames, refs = {}, {}
    from base64 import b64decode
    tables = {k: b64decode(v, validate=True) for k, v in catalog.table.get("alphabet_tables", {}).items()}
    for filename, row in recipe["shards"].items():
        path = str(root / filename)
        header, start, size = checked_tensor_header(path)
        tensors = header.keys() - {"__metadata__"}
        require(tensors == set(row["tensors"]) and size - start == row["payload_bytes"],
                f"tensor roster or payload differs in catalog shard {filename}")
        mapping = dict.fromkeys(tensors, filename)
        headers = {path: (header, start, size)}
        remaining = set(tensors)
        require(len(row["groups"]) == len(row["modules"]), f"config groups differ in catalog shard {filename}")
        format_binding = verify_manifest_formats(filename, row, catalog.frame_formats.get(filename), catalog.mixed_formats, config)
        if (raw := catalog.frame_formats.get(filename)) in RAW_EMBEDDING_FORMATS:
            tensor, = remaining
            owner, runtime = censused_embedding_owner(tuple(config["architectures"]), tensor)
            begin, end = header[tensor]["data_offsets"]
            source = [header[tensor]["dtype"], header[tensor]["shape"], file_range_sha256hex(path, start + begin, end - begin)]
            host = ({"host_pinned": host_pinned_record(tensor, source[1], catalog.parallelism["tp_size"])}
                    if raw == HOST_BF16_FORMAT else {})
            require(source == fixed_source["lookup_source"] and source[0] == "BF16"
                    and owners[blocks[filename]] == [owner, runtime] and row.get("runtime_module", owner) == runtime
                    and tensor not in fixed_source["bytes"] and row.get("host_pinned") == host.get("host_pinned"),
                    "raw embedding differs from the source or owner")
            placement = {"embed_placement": "device"} if raw == "BF16" and row.get("embed_placement") == "device" else {}
            frames[filename] = dict(lookup_source=source, **host, **placement, **frame_module_identity(owner, runtime))
            embeddings.append(source[1][0])
            continue
        if row["modules"]:
            (name, module), = row["modules"].items()
            group, = row["groups"].values()
            roles = module["roles"]
            head = len(roles) == 1 and roles[0]["tensor"].removesuffix(".weight") in head_names
            use = TableUse(tables)
            remaining.difference_update(verified_module_tensors(
                name, module, group, root, mapping, remaining, headers, head=head, tables=use,
                stored_blobs=stored_blobs if tables else None))
            if use.used:
                refs[filename] = sorted(use.used)
            runtime = row.get("runtime_module", name)
            require(owners[blocks[filename]] == [name, runtime],
                    f"verified frame identities differ from priced frames at {filename}")
            if head:
                heads.append(roles[0]["rows"])
                expected = censused_head_owner(tuple(config["architectures"]), roles[0]["tensor"])
                require(name == expected, f"producer module differs from the construction census at {filename}")
            elif module.get("structure") == "embedding_gather":
                embeddings.append(roles[0]["rows"])
                owner, expected = censused_embedding_owner(tuple(config["architectures"]), roles[0]["tensor"])
                require(name == owner, f"embedding producer module differs from the construction census at {filename}")
            else:
                expected = profile.to_vllm_internal_name(blocks[filename])
            require(runtime == expected, f"runtime module differs from the profile or construction census at {filename}")
            frames[filename] = dict(frame_identity(module, operative_frame_scales(name, module)),
                                    **frame_module_identity(name, runtime), **format_binding)
            require(not remaining, f"unowned tensor in catalog frame {filename}")
        for name in remaining:
            require(name not in passthrough, f"duplicate fixed source tensor {name}")
            component = components.get(filename)
            require(component == ("ple" if name in ple else optional_component(name, config) or "base"),
                    f"wrong checkpoint component for fixed source tensor {name}")
            if component == "ple":
                native = fixed_source.get("ple_shards")
                if native:
                    require(native.get(filename) == catalog.shards[filename]["sha256"]
                            and header[name]["dtype"] == fixed_source["tensors"][name][0],
                            f"offloaded table differs from source at {name}")
                else:
                    require(header[name]["dtype"] == "BF16", f"host PLE tensor must be BF16 at {name}")
                offloaded[name] = filename
            embedding = is_embedding_weight(name, config)
            if embedding or name.removesuffix(".weight") in head_names:
                shape = header[name]["shape"]
                require(len(shape) == 2, f"expected a vocabulary matrix at {name}")
                (embeddings if embedding else heads).append(shape[0])
            begin, end = header[name]["data_offsets"]
            passthrough[name] = end - begin
            identities[name] = [header[name]["dtype"], header[name]["shape"],
                                file_range_sha256hex(path, start + begin, end - begin)]
    require_used_tables(tables, refs)
    require(refs == catalog.table.get("alphabet_refs", {}), "catalog shared alphabet references differ")
    require(ple == offloaded, "host PLE shard inventory differs from the source plan")
    require_fixed_source_bytes(fixed_source["bytes"], passthrough)
    require(fixed_source["tensors"].keys() == passthrough.keys(), "fixed source identity roster differs")
    require_fixed_source_identity(fixed_source["tensors"], identities)
    require(embeddings, "missing input embedding")
    require(heads or any(tie_word_embeddings_flags(config)), "missing untied output head")
    _validate_tokenizer(root, catalog.table["assets"], config, min(embeddings + heads))
    return codec.sha256(frames)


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


def checkpoint_documents(catalog, choice, recipe, config, args, draft_layers, sidecar):
    from tessera.metadata import fp4_predicate_record, module_activation_contract, requires_input_global_scale

    from .activation_operators import checkpoint_method

    modules, groups, mapping = _checkpoint_parts(recipe, choice.shards)
    selected = set(choice.shards)
    for key, enabled in zip(("vision", "mtp"), (choice.vision, choice.mtp), strict=True):
        names = set(catalog.components[key]["shards"])
        require((bool(names) and names <= selected) if enabled else names.isdisjoint(selected),
                f"selected {key} shard roster differs")
    require(set(mapping.values()) == selected, "checkpoint shard roster differs")
    for shard in selected:
        row = recipe["shards"][shard]
        fmt = catalog.frame_formats.get(shard)
        require(fmt is None or fmt in catalog.allowed[choice.edition]
                or (shard in catalog.fixed_formats and (
                    (shard in catalog.components["base"]["shards"] and shard.startswith("embed-tokens-"))
                    or tier_admits(choice.edition, fmt, fixed=True))),
                f"{choice.edition} checkpoint contains an excluded format")
        verify_manifest_formats(shard, row, fmt, catalog.mixed_formats, config)
    method = checkpoint_method(module_activation_contract(g["scheme"]["family"], g["scheme"], name)
                               for name, g in groups.items() if g["scheme"]["family"] != MCW1_FAMILY)  # weight-only
    quant = recipe["quantization"]
    raw = {s: recipe["shards"][s]["tensors"][0].removesuffix(".weight") for s in sorted(selected)
           if catalog.frame_formats.get(s) in RAW_EMBEDDING_FORMATS}
    pinned = {owner: recipe["shards"][s]["host_pinned"] for s, owner in raw.items()
              if catalog.frame_formats[s] == HOST_BF16_FORMAT}
    if raw:
        quant = quant | dict(ignore=sorted(quant["ignore"] + list(raw.values())))
    declared = {owner: "host_pinned" if owner in pinned else "device"
                for s, owner in raw.items()
                if owner in pinned or HOST_BF16_FORMAT in catalog.formats
                or recipe["shards"][s].get("embed_placement") == "device"}
    if declared:
        # Tessera C10 can move a raw lookup to host RAM. Any declared or dual-mode menu states its chosen placement.
        require(tessera_supports_embed_placement(), "the pinned Tessera cannot serve a declared embed_tokens placement")
        quant["embed_placement"] = declared
    config["quantization_config"] = quant | dict(quant_method=method, config_groups=groups)
    validate_serving_targets(config["quantization_config"], modules, architectures=config.get("architectures"))
    checkpoint_size = sum(catalog.shards[name]["bytes"] for name in selected)
    payload = sum(recipe["shards"][name]["payload_bytes"] for name in selected)
    evidence = recipe["manifest"]
    routed = {name: row for name, row in modules.items() if row.get("structure") == "routed_moe"}
    moe = evidence["routed_moe"]
    roles = [role for row in routed.values() for role in row["roles"]]
    parallel = evidence.get("parallelism", {"tp_size": 1})
    degree = parallel_rank_count(parallel, routed=bool(routed or moe.get("modules")))
    host = host_bytes_by_world_rank(pinned, degree)
    disk_copy = sum(row["host_resident_bytes"] for row in pinned.values())
    passthrough = sum(recipe["shards"][name]["passthrough_bytes"] for name in selected) - disk_copy  # GPU-resident only
    from inspect import signature
    from tessera.serving_parts import summarize_modules
    data, record = sidecar
    supported = "host_resident_bytes" in signature(summarize_modules).parameters  # Tessera C10
    kwargs = {"host_resident_bytes": sum(host)} if sum(host) and supported else {}
    totals = summarize_modules(modules, passthrough, checkpoint_size + len(data), sidecar_bytes=len(data), **kwargs)
    if sum(host):
        totals.setdefault("host_resident_bytes", sum(host))
    if degree > 1:
        sizes = [0] * degree
        for shards, row in recipe["resident_backings"]:
            if not shards or selected.intersection(shards):
                sizes = [a + b for a, b in zip(sizes, row, strict=True)]
        totals["per_rank"] = dict(**parallel, mtp_draft_layers=draft_layers,
            ranks=[dict(rank=i, items=dict(resident_tensors_bytes=n), total_bytes=n) for i, n in enumerate(sizes)],
            note="The census covers the text model and excludes optional heads.")
    elif evidence["per_rank"]:
        items = dict(
            routed_moe_resident_mode_bytes=sum(row["resident_bytes_resident_mode"] for row in routed.values()),
            dense_static_input_scale_bytes=4 * sum(
                requires_input_global_scale(module_activation_contract(row["family"], row, name))
                for name, row in modules.items()
                if name not in routed and row.get("structure") != "embedding_gather" and evidence["pricing_backend"] == "cuda"),
            mtp_draft_embed_head_duplicate_bytes=recipe["mtp_duplicate_bytes"] if choice.mtp else 0)
        if emb_mods := [row for row in modules.values() if row.get("structure") == "embedding_gather"]:
            items["embedding_gather_bytes"] = sum(row["resident_bytes_resident_mode"] for row in emb_mods)
        totals["per_rank"] = dict(**parallel, mtp_draft_layers=draft_layers,
                                  ranks=[dict(rank=0, items=items, total_bytes=sum(items.values()))],
                                  note="These line items exclude other dense tensors and passthrough tensors.")
    for row in totals.get("per_rank", {}).get("ranks", ()) if host else ():
        if size := host[row["rank"]]:
            row["host_resident_bytes"] = size
    manifest = {key: evidence[key] for key in ("git", "source", "serving_gate", "requires_lanes")}
    manifest.update({key: evidence[key] for key in WINDOW_POLICY_KEYS if key in evidence})
    if record:
        manifest["shared_alphabets"] = record
    if pinned:
        manifest["host_pinned_modules"] = pinned
    manifest.update(modules=modules, totals=totals, catalog_sha256=codec.sha256(catalog.index),
                    optional_heads=dict(vision=choice.vision, mtp=choice.mtp), required_engine_args=list(args),
                    vllm_fp4_predicate=fp4_predicate_record(method, recipe["quantization"]["format"],
                                                          evidence["fp4_attested"]),
                    routed_moe=moe | dict(
                        disposition=("mixed" if moe["modules"] else "quantized") if routed else "passed_through_bf16",
                        quantized_stacks=sorted(routed), quantized_logical_units=len(roles),
                        quantized_source_tensors=len({role.get("source_tensor", role["tensor"]) for role in roles})))
    return config, dict(metadata=dict(total_size=payload), weight_map=mapping), manifest


def _checkpoint_parts(recipe, shards):
    modules, groups, mapping = {}, {}, {}
    for name in shards:
        row = recipe["shards"][name]
        tensors = row["tensors"]
        require(tensors and mapping.keys().isdisjoint(tensors), "selected shards have duplicate or missing tensors")
        require(modules.keys().isdisjoint(row["modules"]) and groups.keys().isdisjoint(row["groups"]),
                "selected shards have duplicate Tessera modules")
        modules.update(row["modules"])
        groups.update(row["groups"])
        mapping.update(dict.fromkeys(tensors, name))
    return modules, groups, mapping
