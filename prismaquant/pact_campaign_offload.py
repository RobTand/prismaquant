"""Compose regular-file checkpoint views for a body export and shared BF16 shards."""
from collections import defaultdict
from concurrent.futures import wait
from pathlib import Path
import os
import stat

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_range_sha256hex, file_sha256hex
from .pact_campaign_io import bind_source, campaign_json, pin, read_pin, require, source_model_config, write
from .pact_campaign_roles import validate_serving_targets
from .source_read_plan import read_safetensors_header, read_tensor_header, tensor_span
from .streamed_model_identity import sha256_files

from .pact_campaign_io import INDEX, loader_inventory, readonly_files


def verify_shared_source(model, src, shared):
    """Prove whole-file identity or compare the tensor byte ranges of split shards."""
    for filename, ref in shared["files"].items():
        path = Path(ref["source"])
        require(file_sha256hex(path) == ref["sha256"], f"shared shard digest differs at {path}")
        keys = [k for k, f in shared["weight_map"].items() if f == filename]
        original = {model / src[k] for k in keys}
        if len(original) == 1 and next(iter(original)).name == filename:
            require(file_sha256hex(next(iter(original))) == ref["sha256"], f"source shard differs at {filename}")
            continue
        headers = {p: read_safetensors_header(str(p)) for p in {*original, path}}
        for key in keys:
            spans = [tensor_span(*headers[p], str(p), key) for p in (model / src[key], path)]
            digests = [file_range_sha256hex(p, start, end - start) for p, start, end in spans]
            require(digests[0] == digests[1], f"shared BF16 values differ for {key}")


def bind_shared_view(shared, checkpoint, active):
    paths = [checkpoint/filename for filename in shared["files"]]
    readonly_files(paths)
    for (filename, ref), digest in zip(shared["files"].items(), sha256_files(paths)):
        require(digest == ref["sha256"], f"changed served BF16 rows in {filename}")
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
    bind_shared_view(shared, checkpoint, active)
    # Unchanged body files bind by their whole-file digest. The split shard binds by tensor.
    verified = {}
    headers = {}
    for key in original.keys() - shared["weight_map"].keys():
        pair = source / original[key], checkpoint / active[key]
        if pair not in verified:
            verified[pair] = pair[0].samefile(pair[1]) or file_sha256hex(pair[1]) == file_hashes[original[key]]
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
    headers = {}
    records = {}
    for key in sorted(keys):
        require(key in mapping and Path(mapping[key]).name == mapping[key], f"missing passthrough {key}")
        path = root / mapping[key]
        if path not in headers:
            headers[path] = read_safetensors_header(str(path))
        header = headers[path]
        _, start, end = tensor_span(*header, str(path), key)
        row = header[0][key]
        records[key] = [row["dtype"], row["shape"], file_range_sha256hex(path, start, end-start)]
    return records


def authenticated_fixed_source(plan, expected_files):
    from tessera.checkpoint_identity import SourceSnapshot, source_identity
    from tessera.source_digest_cache import SourceDigestCache

    model = Path(plan["model"])
    snapshot = SourceSnapshot(model, SourceDigestCache.fingerprint)
    source = source_identity(model, snapshot=snapshot)
    bind_source(plan, source, expected_files)
    identities = passthrough_identity(model, source["tensors"], plan["fixed_source_bytes"])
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
    model, root, mapping, identities = Path(plan["model"]), base / override["directory"], {}, {}
    for name, digest in stamp["files"].items():
        layout = {key: row for key, row in checked_tensor_header(str(model / name))[0].items() if key != "__metadata__"}
        require(mapping.keys().isdisjoint(layout), f"duplicate tensor in MTP source shard {name}")
        mapping.update(dict.fromkeys(layout, name))
        identities |= pinned_shard_identities(root / name, digest, layout, copy and copy / name)
    return stamp, mapping, identities


def mtp_source_identities(plan, base, override, source_files, identities):
    """Take MTP identities from a second source whose other bytes equal the plan source."""
    from .pact_campaign_roles import optional_component
    from .staged_manifest import open_regular

    stamp = mtp_source_stamp(override)
    require(stamp["files"].keys() <= source_files.keys(), "MTP source files must be plan source shards")
    digests = {}
    for name in ("config.json", INDEX):
        try:
            with os.fdopen(open_regular(str(base / override["directory"] / name)), "rb") as handle:
                digests[name] = bytes_sha256hex(handle.read())
        except FileNotFoundError:
            require(name == INDEX, "MTP source has no config.json")
    require(digests["config.json"] == plan["config_sha256"] and digests.get(INDEX) == plan["index_sha256"],
            "MTP source config or index differs from the plan source")
    _, mapping, new = read_mtp_source(plan, base, override)
    mtp = {key for key in identities.keys() | new.keys() if optional_component(key) == "mtp"}
    require(mtp and mtp <= new.keys() & identities.keys(), "MTP source shards must hold every passthrough MTP tensor")
    old = passthrough_identity(Path(plan["model"]), mapping, mapping)
    changed = sorted(key for key in new if key not in mtp and old[key] != new[key])
    require(not changed, f"MTP source changes non-MTP tensors {changed}")
    return stamp, identities | {key: new[key] for key in mtp}


def composed_index(body, mapping, shared):
    payload = sum(end-start for name in set(mapping.values())
                  for row in read_tensor_header(body/name).values() for start,end in [row["data_offsets"]])
    return dict(metadata=dict(total_size=payload+shared["payload_bytes"]), weight_map=mapping | shared["weight_map"])


def read_rank_frame_receipt(plan, modules, checkpoint, campaign):
    from .pact_campaign_io import runtime_command

    return runtime_command(["-m", "tools.pact_runtime_rank_frames"],
                           dict(plan=plan, modules=modules, checkpoint=str(checkpoint), campaign=campaign))


def bind_export(checkpoint, plan, binding, *, composed=True, modules=None, campaign=None):
    """Check the files that the loader will open against the completed export."""
    mapping = loader_inventory(checkpoint)
    index = checkpoint/INDEX
    shared = plan["shared_files"] if composed else {}
    expected_index = binding["index_sha256" if composed else "body_index_sha256"]
    require(binding["files"].keys() == set(binding["tensors"].values())
            and binding["files"].keys().isdisjoint(shared.get("files", {}))
            and binding["tensors"].keys().isdisjoint(shared.get("weight_map", {}))
            and mapping == binding["tensors"] | shared.get("weight_map", {})
            and (file_sha256hex(index) if index.exists() else None) == expected_index
            and file_sha256hex(checkpoint/"config.json") == binding["config_sha256"]
            and sha256_files([checkpoint/name for name in binding["files"]]) == list(binding["files"].values()),
            "served body or configuration differs from export")
    if shared:
        bind_shared_view(shared, checkpoint, mapping)
    if composed and plan["tensor_parallel"] > 1:
        require(campaign is not None, "missing rank-frame campaign inputs")
        observed = read_rank_frame_receipt(plan, modules, checkpoint, campaign)
        require(observed == binding["rank_frames"], "served rank frames or roles differ from producer")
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
    original = source_identity(model, snapshot=snapshot)
    bind_source(plan, original, read_pin(base, spec["source_files"]))
    src = original["tensors"]
    require(skip and skip <= src.keys(), "offloaded tensors differ from source")
    verify_shared_source(model, src, shared)
    by_file = defaultdict(set)
    for tensor, name in src.items():
        require(Path(name).name == name, "source shard name must be flat")
        by_file[name].add(tensor)
    mapping, mounts = {}, {}
    total = 0
    for name, tensors in by_file.items():
        keep = tensors - skip
        if not keep:
            continue
        path = model / name
        header = read_tensor_header(path)
        require(header.keys() == tensors, f"source roster differs at {name}")
        total += sum(header[k]["data_offsets"][1] - header[k]["data_offsets"][0] for k in keep)
        if keep != tensors:
            mounts[name] = name
            with safe_open(path, framework="pt", device="cpu") as handle:
                save_file({k: handle.get_tensor(k) for k in sorted(keep)}, output / name)
        else:
            mounts[name] = str(path)
        mapping.update(dict.fromkeys(keep, name))
    index = write(output, INDEX, codec.encoded(dict(metadata=dict(total_size=total), weight_map=mapping)))
    for path in model.iterdir():
        if path.suffix in (".json", ".txt", ".jinja", ".model") and path.name != "model.safetensors.index.json":
            mounts[path.name] = str(path)
    mounts[INDEX] = INDEX
    write(output, "mounts.json", codec.encoded({k:dict(source=v, read_only=True) for k,v in mounts.items()}))
    write(output, "shared_proof.json", codec.encoded(dict(plan_inputs_sha256=spec["plan_inputs"]["sha256"],
          source_files=spec["source_files"]["sha256"], body_index_sha256=index["sha256"], tensors=mapping,
          files={n: file_sha256hex(output/n) if mounts[n] == n else original["files"][n] for n in set(mapping.values())},
          passthrough=passthrough_identity(model, src, plan["fixed_source_bytes"].keys() - skip),
          authenticated_shared_files={k:r["sha256"] for k,r in shared["files"].items()})))

    snapshot.require_unchanged()


def bind_body(spec, base, plan, source_id):
    """Return the body-source proof once ``source_id`` is exactly that body."""
    proof = read_pin(base, spec["shared_proof"])
    require(proof["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
            and proof["source_files"] == spec["source_files"]["sha256"]
            and source_id["config_sha256"] == plan["config_sha256"]
            and source_id["auxiliary_sha256"][INDEX] == proof["body_index_sha256"]
            and (source_id["tensors"], source_id["files"]) == (proof["tensors"], proof["files"]),
            "export body differs from authenticated source")
    return proof


def export_source(plan, spec, base, *, body, container):
    """Keep the authenticated checkpoint under one snapshot until the last weight read."""
    from tessera.checkpoint_identity import SourceSnapshot, source_identity
    from tessera.source_digest_cache import SourceDigestCache
    from .pact_campaign_io import require_body_view

    source = Path(spec["body_source"] if body else plan["model"])
    if body and not container:
        require_body_view(spec, base)  # Reject links and FIFOs before the first read.
    config = source_model_config(plan, source=source)
    cache = None
    if "source_digest_cache" in spec:
        path = Path(spec["source_digest_cache"])
        path.mkdir(exist_ok=True, parents=True)
        cache = SourceDigestCache(path, source=source)
    snapshot = SourceSnapshot(source, SourceDigestCache.fingerprint)
    loader_inventory(source, snapshot=snapshot, readonly=container)
    identity = source_identity(source, digest_cache=cache, snapshot=snapshot)
    if body and not container:
        require_body_view(spec, base)  # Check the inodes that the snapshot now watches.
    proof = bind_body(spec, base, plan, identity) if body else None
    if not body:
        bind_source(plan, identity, read_pin(base, spec["source_files"]))
    return source, config, identity, snapshot, cache, proof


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
        os.link((mounts.path.parent / entry["source"]).resolve(strict=True), output / name)
    snapshot = SourceSnapshot(output, SourceDigestCache.fingerprint)
    bind_body(spec, base, plan, source_identity(output, snapshot=snapshot))
    snapshot.require_unchanged()


def arm_view(spec, base, output):
    """Add shared shard mounts to an exported body without copying a tensor per arm."""
    plan = read_pin(base, spec["plan_inputs"])
    shared = plan["shared_files"]
    proof = read_pin(base,spec["shared_proof"])
    require(proof["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
            and proof["authenticated_shared_files"] == {k:r["sha256"] for k,r in shared["files"].items()},
            "shared shards do not match the authenticated body-source preparation")
    body = (base / spec["body"]).resolve()
    if "export_binding" in spec:
        binding = read_pin(base, spec["export_binding"])
        require(binding["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                and binding["source_files_sha256"] == proof["source_files"], "different body export")
        bind_export(body, plan, binding, composed=False)
        mapping = binding["tensors"]
    else:
        require(spec["body_index"]["sha256"] == proof["body_index_sha256"], "teacher body index differs")
        mapping = read_pin(body, spec["body_index"])["weight_map"]
    require(passthrough_identity(body, mapping, proof["passthrough"]) == proof["passthrough"], "body passthrough differs")
    require(mapping.keys().isdisjoint(shared["weight_map"]), "body export contains offloaded tensors")
    mounts = {p.name: str(p) for p in body.iterdir() if p.name not in (INDEX,"mounts.json","shared_proof.json") and p.is_file()}
    require(all(Path(n).name == n and n in mounts for n in mapping.values()), "incomplete body export")
    require(set(mounts).isdisjoint(shared["files"]), "shared shard collides with a body file")
    paths = [Path(ref["source"]) for ref in shared["files"].values()]
    for path in paths:
        require(stat.S_ISREG(path.lstat().st_mode), f"shared shard digest differs at {path}")
    for path, ref, digest in zip(paths, shared["files"].values(), sha256_files(paths)):
        require(digest == ref["sha256"], f"shared shard digest differs at {path}")
    mounts.update(zip(shared["files"], map(str, paths)))
    write(output, INDEX, codec.encoded(composed_index(body, mapping, shared)))
    mounts[INDEX] = INDEX
    write(output, "mounts.json", codec.encoded({k:dict(source=v, read_only=True) for k,v in mounts.items()}))


def _stage_unit(pair):
    """Hard-link one cached wire. Copy it when the wire is on another file system."""
    import errno
    from shutil import copyfile
    from .pact_campaign_io import publish_wire

    path, target, size, digest = pair
    def populate(pending):
        try:
            os.link(path, pending)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            copyfile(path, pending)
    publish_wire(target, size, digest, populate, source=path)


def _stage_cached_units(directory, catalogs):
    from .io_engine import DigestVerifyPool
    from .pact_campaign_io import catalog_roles

    units, staged, bindings, other_sources = {}, {}, [], {}
    for root, catalog, assignments in catalogs:
        for name, fmt in assignments.items():
            for row in catalog_roles(catalog, fmt, name):
                path = Path(row["rel_path"])
                if root is not None:
                    require(not path.is_absolute(), f"MTP wire path must be relative: {path}")
                    path = (root / path).resolve()
                    require(path.is_relative_to(root), f"MTP wire path escapes shard root: {path}")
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
    with DigestVerifyPool() as verifier:
        verifier.verify(list(other_sources), error_message="selected wire size or digest differs from catalog")
    each_on_io_pool(_stage_unit, staged.values())
    each_on_io_pool(_stage_unit, bindings)
    return units, [*staged, *(target for _, target, _, _ in bindings)]


def each_on_io_pool(fn, items):
    """Run ``fn`` on each item on the IO pool. Raise the first failure in item order after all calls end."""
    from .io_engine import ENGINE
    futures = [ENGINE.submit(fn, item) for item in items]
    wait(futures)
    [future.result() for future in futures]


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

    if embedding:
        record = units[embedding]
        seal = record["identity"]["encoder_source_sha256"]
        current = cached_unit.encoder_source_sha256()
        if tree is None:
            require(_producer_seal(units) == current, "cached producer differs from pinned Tessera")
        else:
            body = {name: unit for name, unit in units.items() if name != embedding}
            historical = _producer_seal(body)
            if seal != historical:
                require(seal == current, "unknown embedding producer seal")

                def child(name, records, package, digest):
                    ref = write(directory, name, codec.encoded(manifest(records)))
                    return dict(manifest=dict(path=str((directory / name).resolve()), sha256=ref["sha256"]),
                                producer_package=dict(path=str(package.resolve()), sha256=digest))

                children = [child("body.json", body, tree / "tessera", historical),
                            child("embedding.json", {embedding: record}, Path(cached_unit.__file__).parent, current)]
                return dict(schema=cached_unit.COMPOSED_CACHE_SCHEMA, source=source, children=children), ()
    return manifest(units), cached_producer_flags(units, tree) if tree is not None else ()


def require_mtp_wire_image(plan, spec, wired, label="MTP"):
    """Sidecar wires use the plan image even when export uses an audited upgrade."""
    from .pact_campaign_io import at_plan_serving_image, plan_serving_image

    image = plan_serving_image(plan) or spec.get("image")
    require(wired.get("environment") == at_plan_serving_image(plan, spec.get("environment"))
            and isinstance(image, str) and image and wired.get("image") == image,
            f"{label} wires and export-arm differ on environment")


def _sidecar_shard(plan, spec, base, key, label, *extra):
    ref = spec[key]
    shard = read_pin(base, ref)
    wired = shard["inputs"]
    for field in ("plan_inputs", "topology", "source_files", *extra):
        expected = spec[field].get("sha256") if isinstance(spec.get(field), dict) else None
        actual = wired[field].get("sha256") if isinstance(wired.get(field), dict) else None
        require(expected and expected == actual, f"{label} wires and export-arm differ on {field}")
    require_mtp_wire_image(plan, spec, wired, label)
    return pin(base, ref).path.resolve().parent, shard


def _embedding_catalog(plan, spec, base):
    emb = plan.get("embedding")
    require(emb, "unexpected embedding_wire without a planned embedding")
    root, shard = _sidecar_shard(plan, spec, base, "embedding_wire", "embedding")
    owner, fmt, catalog = emb["owner"], emb["format"], shard["catalog"]
    require(catalog.keys() == {fmt} and catalog[fmt].keys() == {owner}, "embedding wire differs from planned owner or format")
    row = catalog[fmt][owner]
    require(isinstance(row, dict) and row["identity"]["unit"] == owner and row["identity"]["calibration"] is None
            and row["identity"]["source"]["shape"] == emb["shape"]
            and emb["entry"].items() <= row["identity"]["recipe"].items(), "embedding wire identity differs from plan")
    name = row["rel_path"]
    require(Path(name).name == name == row["file"] and stat.S_ISREG((root / name).lstat().st_mode),
            "embedding wire must be a regular file in its shard directory")
    return root, catalog, {owner: fmt}


def _require_hout_exporter(command, env):
    import subprocess

    help_text = subprocess.run([*command, "--help"], check=True, stdout=subprocess.PIPE, text=True, env=env).stdout
    require("--hout-diags" in help_text.split(), "weighted export requires Tessera export_serving --hout-diags")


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
    the source snapshot fences them from hashing to the end of the export.
    Tessera runs from the tree this process imported, which the launcher
    checked, and writes no bytecode into it.
    """
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    from tessera.checkpoint_identity import source_identity
    import tessera
    from .pact_campaign_io import container_stage
    from .tessera_reuse_authority import AUTHORITY_PATH
    from .pact_campaign_io import measured_environment, require_plan_serving_image, require_spark_host
    from .pact_campaign_plan import output_head_tensor
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, require_pinned_tessera_runtime

    device = spec.get("device", "cpu")
    require(device in ("cpu", "cuda"), "device must be cpu or cuda")
    require((cached_producer is None) == (spec.get("cached_producer_commit") is None), "export-arm needs the checked tree of its cached producer")
    if device == "cuda":
        require_spark_host()  # Only a Spark export holds a GPU.
    plan = read_pin(base,spec["plan_inputs"])
    embedding = _embedding_catalog(plan, spec, base) if "embedding_wire" in spec else None
    container = container_stage()
    # A container always names its launcher image, even for a plan with no environment pins.
    digest = os.environ.get("PACT_IMAGE_DIGEST")
    require(not container or digest and spec["image"].endswith("@" + digest), "launcher image differs from campaign")
    measured_environment(plan, spec, "serving", launcher=container, upgrade=True)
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
        mtp_root, mtp_shard = _sidecar_shard(plan, spec, base, "mtp_wires", "MTP", "mtp_hessian_reference")
        mtp_inputs = mtp_shard["inputs"]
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
        plan, spec, base, body=bool(plan["shared_files"]), container=container)
    passthrough = proof["passthrough"] if proof else passthrough_identity(source, source_id["tensors"], plan["fixed_source_bytes"])
    exporter = [sys.executable, "-B", "-m", "tessera.export_serving"]
    imports = os.pathsep.join(str(Path(m.__file__).resolve().parents[1]) for m in (sys.modules[__package__], tessera))
    env = os.environ | {"TESSERA_GIT": runtime_pin.producer_commit, "PYTHONPATH": imports, "PYTHONDONTWRITEBYTECODE": "1"}
    if hout is not None:
        _require_hout_exporter(exporter, env)
    with TemporaryDirectory(dir=output,prefix=".cache-") as tmp:
        directory = Path(tmp)
        catalogs = [(None, table["catalog"], assignment)]
        if mtp_wires_bundle is not None:
            mtp_assignments = {name: fmt for mod, fmt in mtp_plan["formats"].items() for name in mtp_plan["members"][mod]}
            catalogs.append((*mtp_wires_bundle, mtp_assignments))
        if embedding:
            catalogs.append(embedding)
        units, staged = _stage_cached_units(directory, catalogs)
        hessian_arg = (_write_hessian_collection(directory, [(hessian.path, hessian.sha256),
                                                             (mtp_hessian.path, mtp_hessian.sha256)])
                       if mtp_hessian is not None else hessian.path)
        document, flags = _cache_manifest(directory, source_id, units, cached_producer, embedding and plan["embedding"]["owner"])
        manifest = write(directory, "manifest.json", codec.encoded(document))
        destination = directory / "part" if head_image else checkpoint
        cmd = [*exporter,str(source),str(destination),"--plan-json",str(plan_path),
               "--device",device,"--cached-units",str(directory/manifest["path"]),"--hessian",str(hessian_arg),
               "--producer-authority",str(AUTHORITY_PATH),"--source-digest-cache",str(cache_path)]
        if hout is not None:
            from safetensors.torch import save_file
            weights_path = directory / "hout_diags.safetensors"
            save_file(hout, str(weights_path))
            cmd.extend(("--hout-diags", str(weights_path)))
        if head_image:
            cmd.extend(("--partition", "0/1", "--partition-runtime-image", head_image,
                        "--fit-tp-size", str(plan["tensor_parallel"])))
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
    manifest = campaign_json((checkpoint / "tessera_serving_manifest.json").read_bytes())
    validate_serving_targets(quantization, manifest["modules"], architectures=config.get("architectures"))
    snapshot.require_unchanged()
    exported = source_identity(checkpoint)
    index_sha = (codec.sha256(composed_index(checkpoint, exported["tensors"], plan["shared_files"]))
                 if plan["shared_files"] else exported["auxiliary_sha256"].get(INDEX))
    require(passthrough_identity(checkpoint, exported["tensors"], passthrough) == passthrough,
            "export changed a passthrough tensor")
    rank_frames = []
    if plan["tensor_parallel"] > 1:
        from .pact_campaign_plan import deployed
        modules, _ = deployed(plan, topology, manifest, config=config, files=exported["files"])
        rank_frames = read_rank_frame_receipt(plan, modules, checkpoint, spec)
    write(output, "export_binding.json", codec.encoded(dict(plan_inputs_sha256=spec["plan_inputs"]["sha256"],
          source_files_sha256=table["source_files"]["sha256"], rank_frames=rank_frames, index_sha256=index_sha,
          **({"image": spec["image"]} if "image" in spec else {}), body_index_sha256=exported["auxiliary_sha256"].get(INDEX),
          manifest_sha256=file_sha256hex(checkpoint/"tessera_serving_manifest.json"),
          **{k:exported[k] for k in ("config_sha256", "files", "tensors")})))
    write(output,"source_digest_receipt.json",codec.encoded(source_cache.receipt()))
