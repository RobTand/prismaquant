"""The Stage B quantum head, read once at prepare (PQ #1010).

Every Stage B layer quantum used to repeat the whole campaign's metadata
intake before its first GPU allocation: ``load_measured_anchor_input`` over
the merged checkpoint (7.2 GB), the merged cost pickle, all 36,423 journal
shards and a stat of every wire and render, then the resource and served
activation policy re-derivations. None of those reads were declared, and all
of them answer the same question for every layer.

This module moves that intake to the metadata producer. The producer runs it
once (:func:`build_head_slices`) and publishes one **head slice** per layer:
a canonical JSON document holding exactly what a quantum's head checks and
uses -- the layer's candidate roster, the campaign facts the intake checked
(source model, attention implementation, calibration draw, encoder seal),
the render read bound, the device limits of a verified resource policy, and
the digest-bound head files the quantum still opens (the prepared completion,
the production pickle, the source-identity cache, the served activation
policy). The slice is bound to the prepared completion by digest, as the
Stage A slice (PQ #993) is bound to its receipt, and the record binds the
slice by digest.

The quantum's executable manifest declares the slice and its head files in
its ``head`` phase, and :func:`load_quantum_head` reads them through the
staged whole-file reader. Nothing else under the campaign inputs is opened.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from .cost_stage_checkpoint import canonical_json_bytes, canonical_json_sha256
from .dev_mode import seal_check
from .digests import bytes_sha256hex
from .joint_head_walk_quanta import HEAD_WALK_INPUT_KEYS, PREPARED_SCHEMA
from .joint_layer_quanta import HEAD_FILE_ROLES, HEAD_SLICE_SCHEMA, control_directory

#: The calibration draw fields the quantum compares with the original full
#: draw the campaign's Hessians were fitted on (``run_layer_quantum``).
CALIBRATION_IDENTITY_FIELDS = ("fit_ids_sha256", "text_sha256", "nsamples",
                               "seqlen", "seed")


class HeadSliceRefused(ValueError):
    """A head slice that is foreign, stale or tampered: refuse before any work."""


def _refuse(condition, message):
    if not condition:
        raise HeadSliceRefused(message)


def _same(actual, expected, label):
    _refuse(actual == expected, f"{label}: {actual!r} != {expected!r}")


def _seal(actual, expected, label, *, message=None):
    """A run seal (PQ #1147): certified mode refuses exactly as ``_same`` (or
    with ``message``); dev mode prints a ``[DEV-MODE]`` line and continues."""
    seal_check(label, expected, actual, where="Stage B head slice",
               refusal=lambda: HeadSliceRefused(
                   message if message is not None
                   else f"{label}: {actual!r} != {expected!r}"))


def _hex64(value) -> bool:
    return (type(value) is str and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def read_joint_stage_plan(path, digest, *, projection_runtime=True, defer_pool_reads=False):
    """Check the bound Stage A/B inputs before a stage allocates a device."""
    from .cost_stage_checkpoint import MAX_UNIT_IO_WORKERS
    from .glm_source_derivative import normalize_source_derivative
    from .joint_eval_panel import evaluation_execution, validate_panel_descriptor
    from .joint_projection_backend import normalize_projection_backend, require_qualified_environment
    from .joint_statistics_replay import operator_window_policy
    from .exact_activation_contract import normalize_verified_activation_load
    from .stage_inputs import bound, read_bound, source_prefetch
    from .streamed_boundary_artifacts import check_boundary_storage

    config = json.loads(read_bound({"path": str(path), "sha256": digest}, "joint stage plan"))
    _same(config.get("schema"), "prismaquant.joint_aura.plan.v1", "joint stage plan schema")
    _refuse(config.get("historical_encoder_reuse") is None, "historical encoder reuse is retired")
    inputs = config.get("inputs")
    _refuse(isinstance(inputs, dict), "joint stage plan requires an inputs block")
    bindings = {key: inputs[key] for key in HEAD_WALK_INPUT_KEYS if key in inputs}
    bindings["canonical_capture"] = config.get("canonical_capture")
    for key in ("source_identity_cache", "source_digest_cache"):
        if config.get(key) is not None:
            bindings[key] = config[key]
            if not defer_pool_reads:
                bound(config[key], key)
    for key, item in bindings.items():
        _refuse(isinstance(item, dict) and set(item) == {"path", "sha256"}
                and isinstance(item["path"], str) and isinstance(item["sha256"], str),
                f"{key}: exactly a bound path/SHA256 pair is required")
    source_prefetch(config)
    execution = config["execution"]
    normalize_source_derivative(execution.get("source_derivative"))
    scope = config.get("source_scope")
    _refuse(scope is None or isinstance(scope, str) and scope, "invalid source scope")
    window = config.get("qualification_window")
    if window is not None:
        limits = {"max_capture_resident_bytes", "max_load_buffer_bytes", "workspace_reserve_bytes"}
        _refuse(isinstance(window, dict) and set(window) == limits | {"schema"}
                and window["schema"] == "prismaquant.joint_anchor_qualification.v1"
                and all(type(window[k]) is int and window[k] > 0 for k in limits),
                "invalid qualification window")
    if normalize_verified_activation_load(config.get("capture_load_policy")) is not None:
        _refuse(window is not None, "verified capture loading requires explicit qualification windows")
    backend = normalize_projection_backend(execution.get("projection_backend"))
    if projection_runtime and backend["name"] != "torch":
        require_qualified_environment()
    check_boundary_storage(execution.get("boundary_storage"))
    policy = operator_window_policy(config)
    if config.get("joint_eval") is not None:
        validate_panel_descriptor(config["joint_eval"], n_samples=execution["n_calib_samples"],
                                  seqlen=execution["calib_seqlen"],
                                  artifact_sha256=config["calibration_input"]["sha256"])
    if config.get("joint_eval_draw") is not None:
        evaluation_execution(config)
    if config.get("joint_eval") is not None or config.get("joint_eval_draw") is not None:
        _refuse(policy is not None, "joint evaluation requires operator observation windows")
        root = Path(config["output_root"]).resolve()
        _refuse(Path(execution["boundary_storage"]["directory"]).resolve().is_relative_to(root),
                "joint evaluation boundaries must belong to the output root")
    workers = config.get("head_walk_workers")
    _refuse(workers is None or type(workers) is int and 0 < workers <= MAX_UNIT_IO_WORKERS,
            "invalid head walk worker count")
    for key in ("file_hash_workers", "max_render_bytes", "max_gpu_bytes"):
        value = config.get(key, 1 if key == "file_hash_workers" else None)
        _refuse(type(value) is int and value > 0, f"positive {key} required")
    for key in ("n_calib_samples", "calib_seqlen", "probe_microbatch", "n_probes"):
        _refuse(type(execution.get(key)) is int and execution[key] >= (2 if key == "n_probes" else 1),
                f"explicit positive {key} required")
    _refuse(type(execution.get("seed_base")) is int, "explicit probe seed required")
    _same(execution.get("token_scope"), "all", "full-draw joint token scope")
    _same(execution.get("temperature"), 1.0, "joint probe temperature")
    _same(execution.get("production_act_scales"), "0", "campaign optional activation clipping")
    _refuse(config.get("profile_tool") in ("cprofile", "py-spy"), "explicit profiler required")
    _refuse(type(config.get("min_free_gib")) in (int, float) and config["min_free_gib"] >= 0,
            "nonnegative memory floor required")
    return config


def verify_stage_preparation(completion, *, plan_sha256, implementation_sha256,
                             reader_identity, projection_backend):
    """Check the exact reader and completion before using the sealed run inputs."""
    _same(completion.get("schema"), PREPARED_SCHEMA, "prepared schema")
    _same(completion.get("status"), "complete", "prepared completion")
    _same(completion.get("reader_identity"), reader_identity, "prepared reader_identity")
    _seal(completion.get("plan_sha256"), plan_sha256, "prepared plan_sha256")
    _seal(completion.get("implementation_sha256"), implementation_sha256, "prepared implementation_sha256")
    _seal(completion.get("projection_backend"), projection_backend, "prepared projection_backend")


def _check_stage_encoder(digest):
    raise ValueError("cannot verify a retired checkpoint encoder")


def _stage_render_metadata(inputs, memo):
    """Authenticate the census, row receipts, measured costs and checkpoint."""
    import pickle
    from .cost_stage_checkpoint import MANIFEST_SCHEMA, canonical_json_sha256_normalized
    from .interned_json import load_json_file
    from .render_cache_paths import require_injective_cache_filenames
    from .stage_inputs import bound, bound_stat_fence

    def fences():
        return tuple((item["path"], item["sha256"], bound_stat_fence(Path(item["path"])))
                     for item in (inputs[k] for k in HEAD_WALK_INPUT_KEYS))

    before = fences()
    if memo is not None and memo.get("fences") == before and memo["inputs"] == inputs:
        return memo["catalog"]
    paths = {k: bound(inputs[k], k) for k in HEAD_WALK_INPUT_KEYS}
    census = json.loads(paths["census"].read_bytes())
    plan = json.loads(paths["campaign_plan"].read_bytes())
    _same(plan["schema"], "prismaquant.pact_campaign_plan.v1", "campaign plan schema")
    _same(Path(plan["census"]).resolve(), paths["census"].resolve(), "campaign census")
    _same(paths["campaign_receipts"].resolve(), paths["campaign_plan"].resolve().with_name("receipts.json"),
          "campaign receipts")
    receipts = json.loads(paths["campaign_receipts"].read_bytes())
    rows = plan["rows"]
    _refuse(len(rows) == len(receipts["rows"]) == len({r["row_id"] for r in rows})
            and receipts["returncode"] in (0, "0")
            and all(row["rc"] in (0, "0", "-", "") for row in receipts["rows"]),
            "incomplete campaign row receipts")
    owners, groups = {}, {}
    for row in rows:
        root = Path(row["dir"]).resolve() / "cache"
        for name in row["members"]:
            _refuse(name not in owners, f"duplicate source unit {name}")
            owners[name] = root
        for group in row["groups"]:
            _refuse(group not in groups and set(census["anchor_groups"][group]) <= set(row["members"]),
                    f"invalid group membership for {group}")
            groups[group] = row["row_id"]
    _same(owners.keys(), census["unit_shapes"].keys(), "complete census roster")
    _same(groups.keys(), census["anchor_groups"].keys(), "complete census groups")
    _same((len(owners), len(groups)), (inputs["required_source_units"], inputs["required_campaign_groups"]),
          "declared campaign coverage")
    payload = pickle.loads(paths["merged_cost"].read_bytes())
    _same(payload["schema"], "prismaquant.pact_campaign_cost.v1", "measured cost schema")
    _same(payload["currency"], "output_mse_under_route_activation_contract", "measured cost currency")
    provenance = payload["provenance"]
    _refuse(provenance.get("stopped_early") is False and plan["model"] == census["model"] == provenance["model"],
            "incomplete or foreign campaign")
    _same(provenance["campaign_fanout"]["rows"], {r["row_id"]: sorted(r["groups"]) for r in rows}, "fanout")
    _same(payload["costs"].keys(), owners.keys(), "measured cost roster")
    manifest = load_json_file(paths["merged_checkpoint"])
    _same(fences(), before, "stage inputs changed during intake")
    _same(manifest["schema"], MANIFEST_SCHEMA, "checkpoint schema")
    _same(manifest["stage"], RENDER_JOURNAL_STAGE, "checkpoint stage")
    identity = manifest["identity"]
    _same(canonical_json_sha256_normalized(identity, where="render catalog"), manifest["identity_sha256"],
          "checkpoint identity")
    _same(identity["campaign_schema"], payload["schema"], "checkpoint cost schema")
    _same(identity["currency"], payload["currency"], "checkpoint currency")
    _same(identity["units"].keys(), owners.keys(), "checkpoint source roster")
    _same(sorted(item["qname"] for item in manifest["units"]), sorted(owners), "checkpoint unit roster")
    _refuse(_hex64(identity.get("prismaquant_source_sha256")), "missing checkpoint source identity")
    _check_stage_encoder(identity["encoder_source_sha256"])
    formats, coordinates = {}, {}
    for name, root in owners.items():
        measured = sorted(fmt for fmt, row in payload["costs"][name].items()
                          if row.get("output_mse_measured") is True)
        _refuse(measured and set(measured) <= set(identity["units"][name]["menu"]),
                f"{name}: no measured candidates or candidate outside the menu")
        formats[name] = (*measured, "BF16")
        coordinates.setdefault(root, []).extend((name, fmt) for fmt in measured)
    for root, pairs in coordinates.items():
        require_injective_cache_filenames(pairs, where=str(root))
    catalog = census, payload, manifest, owners, formats
    if memo is not None:
        memo.update(inputs=dict(inputs), catalog=catalog, fences=before, loads=memo.get("loads", 0) + 1)
    return catalog


RENDER_JOURNAL_STAGE = "PACT campaign"


def read_render_metadata_file(path, before, label, *, check_path=None):
    """Read regular metadata under one descriptor and path identity."""
    import stat
    from .file_identity import file_stat_signature

    signature = file_stat_signature(before)
    _refuse(stat.S_ISREG(before.st_mode) and before.st_nlink == 1, f"{label} must be a regular file with one link")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
        _same(file_stat_signature(os.fstat(source.fileno())), signature, label)
        raw = source.read(before.st_size)
        _same((len(raw), file_stat_signature(os.fstat(source.fileno()))), (before.st_size, signature), label)
    _same(file_stat_signature((check_path or path).stat()), signature, label)
    return raw


def read_stage_renders(inputs, *, workers=1, scope=None, metadata_memo=None, defer_origins=None):
    """Read the measured catalog. A scoped walk reads metadata only."""
    from .cost_stage_checkpoint import MAX_UNIT_IO_WORKERS, _drive_ordered_units, _load_unit, unit_path
    from .joint_catalog_extension import admitted_hessian_capture_seals, attach_candidate_overlay, hessian_references
    from .joint_head_walk_quanta import merged_checkpoint_parts
    from .render_cache_paths import cache_weight_filename
    from .stage_inputs import bound_stat_fence

    _refuse(type(workers) is int and 1 <= workers <= MAX_UNIT_IO_WORKERS, "invalid render reader count")
    census, payload, manifest, owners, formats = _stage_render_metadata(inputs, metadata_memo)
    names = sorted(owners)
    if scope is not None:
        _refuse("candidate_overlay" not in inputs, "scoped reads require a base catalog")
        lo, hi = scope
        _refuse(0 <= lo < hi <= len(names), "render scope is outside the roster")
        names = names[lo:hi]
    parts = merged_checkpoint_parts(inputs["merged_checkpoint"]["path"])
    _refuse(all(parts / row["file"] == unit_path(parts, row["qname"]) for row in manifest["units"]),
            "noncanonical checkpoint unit path")
    costs = {name: {fmt: payload["costs"][name][fmt] for fmt in formats[name][:-1]} for name in names}
    provenance = payload["provenance"]
    hessian = provenance["hessian"]
    seals = admitted_hessian_capture_seals(costs, references=lambda: hessian_references(payload))
    cells = {}

    def journal(name):
        state = _load_unit(unit_path(parts, name), stage=RENDER_JOURNAL_STAGE, qname=name,
                           identity_sha256=manifest["identity_sha256"])
        _same(state.keys() - {"unservable"}, {"anchors", "wire_records"}, f"{name} journal fields")
        return state

    def load(name):
        unit = manifest["identity"]["units"][name]
        _same(unit["weight"]["shape"], census["unit_shapes"][name], f"{name} source shape")
        state = journal(name)
        records = state["wire_records"]
        _same(sorted(a["format_name"] for a in state["anchors"]), sorted(costs[name]), f"{name} measured roster")
        _same(records.keys(), costs[name].keys(), f"{name} receipt roster")
        result = {}
        for anchor in state["anchors"]:
            fmt = anchor["format_name"]
            row, record = costs[name][fmt], records[fmt]
            label = f"{name}@{fmt}"
            _refuse(row["cost_source"] == "campaign_measured" and row["cost_provenance"] == "measured"
                    and row["currency"] == payload["currency"], f"{label} is not a measured row")
            _refuse(type(anchor["dloss"]) in (float, int) and math.isfinite(anchor["dloss"])
                    and anchor["dloss"] >= 0, f"{label} has an invalid measured loss")
            _same(row["output_mse"], anchor["dloss"], f"{label} measured loss")
            for key in ("activation_contract", "activation_quantized", "input_global_scale", "wire_bytes"):
                _same(row.get(key), anchor.get(key), f"{label} {key}")
            if anchor.get("input_global_scale") is not None:
                _same(anchor["input_global_scale"], unit.get("input_global_scale"), f"{label} checkpoint scale")
                _same(anchor["input_global_scale"], provenance["activation_static_scales"]["units"].get(name),
                      f"{label} measured scale")
            source = record["identity"]
            _same(row["rate_family"], anchor["family"], f"{label} measured family")
            _same(row["body_rate_q256"], anchor["body_rate_q256"], f"{label} measured rate")
            _same(source["recipe"]["q256"], anchor["body_rate_q256"], f"{label} recorded rate")
            _refuse(anchor["qname"] == name == source["unit"] and source["source"] == unit["weight"]
                    and source["encoder_source_sha256"] == manifest["identity"]["encoder_source_sha256"],
                    f"{name}@{fmt}: different recorded source")
            evidence = row["hessian_identity"]
            _same(evidence["applied"], anchor["hessian_applied"], f"{name} Hessian applicability")
            for field in ("supplied", "capture_sha256", "text_sha256", "fit_ids_sha256", "fit_tokens"):
                if field != "capture_sha256" or evidence.get(field) not in seals:
                    _same(evidence.get(field), hessian.get(field), f"{name} measured Hessian {field}")
            if anchor["hessian_applied"]:
                _same(source["calibration"]["hessian"], unit["hessian"], f"{name} recorded Hessian")
            else:
                _same(source.get("calibration"), None, f"{name} unexpected Hessian")
            render = owners[name] / cache_weight_filename(name, fmt)
            _refuse(render.is_file(), f"{name}@{fmt}: prepared render is missing")
            result[name, fmt] = {"render": str(render), "record": record, "anchor": anchor}
        return result

    _drive_ordered_units(names, load, lambda _, rows: cells.update(rows), workers=workers)

    payload_ids = None

    def payload_files(name):
        paths = [owners[name] / cache_weight_filename(name, fmt) for fmt in formats[name][:-1]]
        for record in journal(name)["wire_records"].values():
            leaf = record["file"]
            _refuse(Path(leaf).name == leaf and leaf not in ("", ".", ".."), f"{name} invalid payload path")
            paths.append(Path(provenance["wire_dir"]) / leaf)
        identities = set()
        for path in paths:
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            identities.add((info.st_dev, info.st_ino))
        return identities

    def exclude_payload(info, label):
        nonlocal payload_ids
        if payload_ids is None:
            identities = set()
            _drive_ordered_units(sorted(owners), payload_files, lambda _, ids: identities.update(ids), workers=workers)
            payload_ids = identities
        _refuse((info.st_dev, info.st_ino) not in payload_ids, f"{label} names a payload")

    def origin(pair):
        name, fmt = pair
        cell = cells[pair]
        marker = Path(cell["render"] + ".render_origin.json")
        try:
            info = marker.lstat()
        except FileNotFoundError:
            return "encoded"
        if scope is not None:
            exclude_payload(info, str(marker))
        render = Path(cell["render"])
        try:
            before = bound_stat_fence(render)
            stamp = json.loads(read_render_metadata_file(marker, info, str(marker)))
            _same(bound_stat_fence(render), before, f"{name}@{fmt}: prepared render changed")
        except FileNotFoundError as exc:
            raise HeadSliceRefused(f"{name}@{fmt}: prepared render is missing or its marker disappeared") from exc
        _refuse(stamp.get("schema") == "prismaquant.joint_aura.render_origin.v1"
                and stamp["render_origin"] == "synthesized_from_wire" and stamp["unit"] == name
                and stamp["format_name"] == fmt and stamp["wire_sha256"] == cell["record"]["blob_sha256"],
                f"{marker} names a different render")
        return stamp["render_origin"]

    def origins():
        _drive_ordered_units(list(cells), origin, lambda pair, value: cells[pair].update(render_origin=value),
                             workers=workers if scope is None else 1)

    if defer_origins is None:
        origins()
    else:
        _refuse(scope is not None, "sample requires a scoped base catalog")
        defer_origins(origins, exclude_payload)
    data = SimpleNamespace(inputs=dict(inputs), census=census, payload=payload, manifest=manifest, cells=cells,
                           formats_by_qname={name: formats[name] for name in names}, head_walk_workers=workers,
                           unit_scope=scope)
    if inputs.get("candidate_overlay") is not None:
        _refuse(metadata_memo is None, "candidate overlays require an independent catalog read")
        attach_candidate_overlay(data, inputs["candidate_overlay"])
    return data


def head_slice_bytes(head_slice) -> bytes:
    """The exact bytes a head-slice file carries: its canonical JSON."""
    return canonical_json_bytes(head_slice, where="Stage B head slice")


def head_slice_directory(output_root: str, *, metadata_root: str | None = None) -> str:
    """Where head slices land: the control-metadata namespace (PQ #884)."""
    return control_directory(output_root, "head-slices", metadata_root=metadata_root)


def head_slice_path(output_root: str, layer: int, *,
                    metadata_root: str | None = None) -> str:
    return (head_slice_directory(output_root, metadata_root=metadata_root)
            + f"/layer-{int(layer):03d}.json")


def roster_sha256(formats_by_qname) -> str:
    """One digest of the complete candidate roster, in canonical JSON."""
    return canonical_json_sha256(
        {name: list(formats) for name, formats in formats_by_qname.items()},
        where="Stage B candidate roster")


def _file_binding(role, binding, *, where):
    """``{role, path, sha256, bytes}`` for one digest-bound head file."""
    _refuse(isinstance(binding, dict) and set(binding) == {"path", "sha256"},
            f"{where}: {role} is not a bound path/sha256 pair")
    path = Path(binding["path"])
    _refuse(path.is_absolute() and _hex64(binding["sha256"]),
            f"{where}: {role} binding is not an absolute path with a sha256")
    size = path.stat().st_size
    _refuse(size > 0, f"{where}: {role} at {path} is empty")
    return {"role": role, "path": str(path), "sha256": binding["sha256"],
            "bytes": int(size)}


def build_head_slices(*, config, plan_sha256, prepared, completion,
                      production_cache, data, layers, layer_of,
                      implementation_sha256):
    """Run the campaign-level head gates once and cut one slice per layer.

    The catalog carries the bound roster and existing renders.
    ``prepared`` is the prepared completion's path/sha256 binding,
    ``completion`` its parsed document and ``production_cache`` its loaded
    PWC. Every check the quantum ran against the whole campaign runs here,
    once; the per-layer facts it used go into the slice. Returns
    ``{layer: slice}``.
    """
    from .production_weight_cache import render_read_bound

    where = "Stage B head slice producer"
    _same(completion.get("schema"), PREPARED_SCHEMA, f"{where}: prepared schema")
    _same(completion.get("status"), "complete", f"{where}: prepared completion")
    _seal(completion.get("plan_sha256"), plan_sha256, f"{where}: prepared plan")
    _same(config["model"], data.census["model"], f"{where}: requested source model")
    _same(data.census.get("attention_implementation"), "eager",
          f"{where}: qualified source attention")
    _refuse(data.unit_scope is None,
            f"{where}: a scoped read is not the campaign input")
    formats = {name: list(fmts) for name, fmts in data.formats_by_qname.items()}
    _same(completion["formats_by_qname"], formats,
          f"{where}: prepared exact candidate roster")
    _same(production_cache.metadata["inputs"], data.inputs,
          f"{where}: prepared source bindings")
    _same(dict(data.inputs), dict(config["inputs"]), f"{where}: plan inputs")
    # The quantum binds every render the PWC holds (``require_file_load_sha256``
    # demands the complete roster); the intake's measured cells are that set.
    cells = set(data.cells)
    _same(cells, set(production_cache.weights), f"{where}: PWC render roster")
    verified = production_cache.metadata["verified_cells"]
    _same(set(verified), cells, f"{where}: verified render roster")
    for pair, cell in data.cells.items():
        _same(production_cache.weights[pair], cell["render"], f"{where}: {pair} render path")
        _same(verified[pair]["render_origin"], cell["render_origin"], f"{where}: {pair} render origin")
        _same(verified[pair]["wire_sha256"], cell["record"]["blob_sha256"], f"{where}: {pair} source receipt")
        if "render_file_sha256" in cell:
            _same(verified[pair]["render_file_sha256"], cell["render_file_sha256"], f"{where}: {pair} digest")
        _refuse(_hex64(verified[pair].get("render_file_sha256")),
                f"{where}: {pair} has no prepared render digest")
    max_render = render_read_bound(
        data, max_render_bytes=config["max_render_bytes"])
    draw = data.payload["provenance"]["hessian"]["calibration_identity"]
    calibration_identity = {name: draw.get(name)
                            for name in CALIBRATION_IDENTITY_FIELDS}
    encoder_seal = data.manifest["identity"]["encoder_source_sha256"]
    _refuse(_hex64(encoder_seal), f"{where}: checkpoint encoder seal")

    resource = None
    if config.get("stage_b_resource_policy") is not None:
        from .joint_stageb_resources import verify_policy as verify_resources
        policy = verify_resources(config["stage_b_resource_policy"])
        _same(config["max_gpu_bytes"], policy["limits"]["gpu_bytes"],
              f"{where}: device limit differs from policy")
        resource = {"binding": dict(config["stage_b_resource_policy"]),
                    "limits": dict(policy["limits"])}
    served = None
    if config.get("served_activation_policy") is not None:
        from .joint_served_activation import verify_policy as verify_served
        verify_served(config["served_activation_policy"])
        served = {"binding": dict(config["served_activation_policy"])}

    head_files = [_file_binding("prepared", prepared, where=where),
                  _file_binding("production_cache", completion["production_cache"],
                                where=where)]
    if served is not None:
        head_files.append(_file_binding("served_activation_policy",
                                        served["binding"], where=where))
    if config.get("source_identity_cache") is not None:
        head_files.append(_file_binding("source_identity_cache",
                                        config["source_identity_cache"], where=where))
    if config.get("source_digest_cache") is not None:
        # The identity quantum's proof (PQ #1374/#1392): the GPU row reads it
        # through the declared set, so an uncovered shard refuses before a
        # byte is hashed rather than after an undeclared pool read.
        head_files.append(_file_binding("source_digest_cache",
                                        config["source_digest_cache"], where=where))

    campaign = {
        "plan_sha256": plan_sha256,
        "prepared_sha256": prepared["sha256"],
        "production_pkl_sha256": completion["production_cache"]["sha256"],
        "inputs_sha256": canonical_json_sha256(dict(config["inputs"]),
                                               where="Stage B plan inputs"),
        "roster_sha256": roster_sha256(formats),
        "producer_implementation_sha256": implementation_sha256,
    }
    intake = {
        "source_model": data.census["model"],
        "attention_implementation": data.census["attention_implementation"],
        "calibration_identity": calibration_identity,
        "encoder_source_sha256": encoder_seal,
        "units": len(formats),
        "measured_cells": len(cells),
        # The walk reports one unit per roster unit (``progress_committed``);
        # the slice-mode head reports the same cumulative count once.
        "progress_units": len(formats),
        "max_render_file_bytes": int(max_render),
    }
    by_layer: dict[int, dict] = {}
    for name in formats:
        owner = layer_of(name)
        if owner is not None:
            by_layer.setdefault(int(owner), {})[name] = formats[name]
    slices = {}
    for layer in sorted({int(layer) for layer in layers}):
        members = by_layer.get(layer)
        _refuse(bool(members), f"{where}: the roster holds no unit for layer {layer}")
        slices[layer] = {
            "schema": HEAD_SLICE_SCHEMA,
            "layer": layer,
            "campaign": dict(campaign),
            "intake": {**intake, "layer_formats": {name: members[name]
                                                   for name in sorted(members)}},
            "resource_policy": resource,
            "served_activation_policy": served,
            "head_files": [dict(row) for row in head_files],
        }
    return slices


def verify_head_slice(head_slice, *, layer, prepared_sha256, config,
                      plan_sha256=None):
    """Refuse a slice for another layer, another preparation or another plan.

    The byte digest is the caller's (the record binds it); this checks what
    the bytes say against the quantum's own sealed inputs.
    """
    where = "Stage B head slice"
    _refuse(isinstance(head_slice, dict), f"{where} is not an object")
    _same(head_slice.get("schema"), HEAD_SLICE_SCHEMA, f"{where} schema")
    _refuse(head_slice.get("layer") == int(layer),
            f"{where} is for layer {head_slice.get('layer')!r}, not layer {layer}")
    campaign = head_slice.get("campaign") or {}
    # The slice's campaign bindings are run seals (PQ #1147): dev mode prints
    # each difference and reads the slice's own declared head files.
    _seal(campaign.get("prepared_sha256"), prepared_sha256, f"{where} prepared",
          message=f"{where} is bound to prepared {campaign.get('prepared_sha256')!r}, "
                  f"not the quantum's prepared {prepared_sha256}")
    if plan_sha256 is not None:
        _seal(campaign.get("plan_sha256"), plan_sha256, f"{where} plan",
              message=f"{where} is bound to plan {campaign.get('plan_sha256')!r}, "
                      f"not the quantum's plan {plan_sha256}")
    _seal(campaign.get("inputs_sha256"),
          canonical_json_sha256(dict(config["inputs"]), where="Stage B plan inputs"),
          f"{where} campaign inputs")
    files = {row.get("role"): row for row in head_slice.get("head_files") or []}
    _refuse(len(files) == len(head_slice.get("head_files") or [])
            and set(files) <= set(HEAD_FILE_ROLES),
            f"{where} head files repeat or name an unknown role")
    _seal(files.get("prepared", {}).get("sha256"), prepared_sha256,
          f"{where} prepared head file")
    _same(files.get("production_cache", {}).get("sha256"),
          campaign.get("production_pkl_sha256"), f"{where} production pickle")
    for role, key in (("served_activation_policy", "served_activation_policy"),
                      ("source_identity_cache", "source_identity_cache"),
                      ("source_digest_cache", "source_digest_cache")):
        bound = config.get(key)
        row = files.get(role)
        _seal(None if row is None else {"path": row["path"], "sha256": row["sha256"]},
              None if bound is None else {"path": str(Path(bound["path"])),
                                          "sha256": bound["sha256"]},
              f"{where} {role}")
    resource = head_slice.get("resource_policy")
    _seal(None if resource is None else resource.get("binding"),
          config.get("stage_b_resource_policy"), f"{where} resource policy")
    served = head_slice.get("served_activation_policy")
    _seal(None if served is None else served.get("binding"),
          config.get("served_activation_policy"), f"{where} served activation policy")
    intake = head_slice.get("intake") or {}
    _seal(intake.get("source_model"), config["model"], f"{where} source model")
    _same(intake.get("attention_implementation"), "eager", f"{where} source attention")
    _refuse(isinstance(intake.get("layer_formats"), dict) and intake["layer_formats"],
            f"{where} names no layer roster")
    return files


def read_head_file(row, *, label):
    """One declared head file's bytes: off the stage under the tier policy.

    Without an active staged-tier policy (a direct run, a test) it is the
    same digest-checked pool read the quantum made before.
    """
    from .staged_tier_policy import policy_is_active
    from .staged_whole_file import read_staged_whole_file

    path = Path(row["path"])
    if policy_is_active():
        raw = read_staged_whole_file(path, row["sha256"], label=label)
    else:
        raw = path.read_bytes()
    _refuse(bytes_sha256hex(raw) == row["sha256"],
            f"{label} at {path} does not hash to its bound digest")
    return raw


def read_quantum_head_slice(config, *, record, prepared, plan_sha256):
    """Read and check the record's bound head slice: the first head read.

    Runs before the device envelope is applied, because the envelope's
    verified limits come from here. Returns ``(slice, binding, files)``.
    """
    block = (record.get("executable_readset") or {}).get("head_slice")
    _refuse(isinstance(block, dict) and _hex64(block.get("sha256"))
            and isinstance(block.get("path"), str),
            f"quantum {record.get('quantum_id')!r} binds no head slice")
    _same(block.get("schema"), HEAD_SLICE_SCHEMA, "record head slice schema")
    raw = read_head_file(block, label="head-slice")
    head_slice = json.loads(raw)
    _refuse(head_slice_bytes(head_slice) == raw,
            "head slice file is not its canonical JSON")
    files = verify_head_slice(head_slice, layer=int(record["layer"]),
                              prepared_sha256=prepared["sha256"], config=config,
                              plan_sha256=plan_sha256)
    _same(files["prepared"]["path"], str(Path(prepared["path"])),
          "prepared head file path")
    return head_slice, dict(block), files


def head_slice_limits(head_slice):
    resource = head_slice.get("resource_policy")
    return None if resource is None else dict(resource["limits"])


def read_prepared_head(files):
    """The prepared completion, read once from its declared head entry."""
    return json.loads(read_head_file(files["prepared"], label="prepared"))


def load_quantum_head(config, *, record, head_slice, files, completion,
                      plan_sha256, implementation_sha256, reader_identity,
                      projection_backend, progress_phase=None):
    """The quantum's head intake from its sealed slice (PQ #1010).

    Replaces the full catalog read and the per-quantum policy
    re-derivations in ``run_layer_quantum``. ``completion`` is the parsed
    prepared completion (:func:`read_prepared_head`). Reads, in order: the
    calibration draw, the production pickle and -- when the
    plan binds them -- the served activation policy and the source-identity
    cache. Each is a declared head entry. Returns a namespace with the fields
    ``run_layer_quantum`` consumed from the old intake.
    """
    import pickle

    from .calibration_data import load_calibration_input
    from .production_weight_cache import ProductionWeightCache
    from .joint_run_progress import log_progress

    intake = head_slice["intake"]
    # The policy re-derivations ran under the producer's package, so the
    # slice binds to this executing package exactly as the prepared
    # completion does: certified mode refuses a different implementation,
    # dev mode records it.
    producer = head_slice["campaign"].get("producer_implementation_sha256")
    _seal(producer, implementation_sha256, "head slice producer implementation")
    verify_stage_preparation(
        completion, plan_sha256=plan_sha256, implementation_sha256=implementation_sha256,
        reader_identity=reader_identity, projection_backend=projection_backend)
    _same(roster_sha256(completion["formats_by_qname"]),
          head_slice["campaign"]["roster_sha256"], "prepared candidate roster digest")
    formats_by_qname = {name: tuple(fmts)
                        for name, fmts in completion["formats_by_qname"].items()}
    _same({name: list(formats_by_qname.get(name, ()))
           for name in intake["layer_formats"]},
          intake["layer_formats"], "head slice layer roster")

    _refuse(config.get("historical_encoder_reuse") is None and not completion.get("encoder_source_reuse"),
            "historical encoder reuse is retired")
    _check_stage_encoder(intake["encoder_source_sha256"])

    execution = config["execution"]
    ids, calibration = load_calibration_input(
        config["calibration_input"]["path"],
        expected_sha256=config["calibration_input"]["sha256"],
        n_samples=execution["n_calib_samples"], seqlen=execution["calib_seqlen"])
    for name in CALIBRATION_IDENTITY_FIELDS:
        _same(calibration["provenance"].get(name),
              intake["calibration_identity"].get(name), f"original full draw {name}")

    _same(completion.get("calibration_input"), calibration, "prepared calibration")
    _same(completion.get("production_cache", {}).get("sha256"),
          files["production_cache"]["sha256"], "prepared production pickle")
    cache = pickle.loads(read_head_file(files["production_cache"],
                                        label="production-cache"))
    _refuse(isinstance(cache, ProductionWeightCache),
            "prepared cache is not ProductionWeightCache")
    # Run seals (PQ #1147): dev mode prints each and runs under the plan's
    # own policies.
    _seal(cache.metadata["inputs"], dict(config["inputs"]), "prepared source bindings")
    _seal(completion.get("stage_b_resource_policy"),
          config.get("stage_b_resource_policy"), "prepared Stage B resource policy")
    if config.get("stage_b_resource_policy") is not None:
        cache._joint_stage_b_resource_policy = dict(config["stage_b_resource_policy"])
    _seal(completion.get("served_activation_policy"),
          config.get("served_activation_policy"), "prepared served activation policy")
    if config.get("served_activation_policy") is not None:
        _refuse(record.get("catalog_extension") is not None,
                "served activation policy requires an explicit catalog extension")
        from .joint_served_activation import activate_verified_policy
        activate_verified_policy(
            cache, config["served_activation_policy"],
            json.loads(read_head_file(files["served_activation_policy"],
                                      label="served-activation-policy")))
    verified = cache.metadata["verified_cells"]
    expected = {pair: verified[pair]["render_file_sha256"] for pair in cache.weights}
    _same(len(expected), intake["measured_cells"], "prepared PWC render roster size")
    cache.require_file_load_sha256(
        expected, max_file_bytes=int(intake["max_render_file_bytes"]))
    identity_cache = None
    if "source_identity_cache" in files:
        identity_cache = read_head_file(files["source_identity_cache"],
                                        label="source-identity-cache")
    digest_cache = None
    if "source_digest_cache" in files:
        digest_cache = read_head_file(files["source_digest_cache"],
                                      label="source-digest-cache")
    progress_units = int(intake["progress_units"])
    if progress_phase is not None:
        # The slice attests the units the prepare-time walk verified; the
        # count is reported once, at its final cumulative value, exactly as
        # a resumed walk reports its reverified prefix (#822).
        log_progress(progress_units, progress_phase)
    return SimpleNamespace(
        producer_implementation_sha256=producer, completion=completion, formats_by_qname=formats_by_qname,
        calibration_ids=ids, calibration=calibration, cache=cache,
        identity_cache_bytes=identity_cache,
        digest_cache_bytes=digest_cache,
        units=int(intake["units"]), measured_cells=int(intake["measured_cells"]),
        progress_units=progress_units,
        max_render_file_bytes=int(intake["max_render_file_bytes"]))
