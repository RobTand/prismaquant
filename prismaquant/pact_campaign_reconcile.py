"""PACT controller and its private, single-attempt worker.

The v1 recipe pins plan, draw, measurement, cases, selection, package and execution
documents. Only the target's inputs are required. Draw holds common pins and the
capture, wire and stage1 options. Measurement holds a canary name, placement arms,
export, measure and join options. Cases is a solve spec with price and report
options. Execution supplies common resources and per-stage overrides.
"""

import argparse
from collections.abc import Callable
from contextlib import ExitStack, closing, nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache, partial
from itertools import islice
from math import ceil
import os
from pathlib import Path
import re
import socket
import sqlite3
import subprocess
import sys
import time

from . import dag_flux_backend, g3_dag, pact_checkpoint_catalog, pqx_dsv41_dag
from .artifact_store import ArtifactStore, SourceFence, artifact_tree_fingerprint, artifact_tree_sha256, publish_atomic
from .catalog_rs import rs_hash_files_parallel
from .io_buffers import rename_new_at
from .cost_stage_checkpoint import atomic_write_bytes
from .dag_federated_contracts import (
    CandidateCellRecord, DagModelFamily, FederatedDagStage, TrustedPoolSealContract,
    VolunteerEventKind as Event, VolunteerRoute, validate_dag_stage_order,
)
from .dag_federated_protocol import (
    EXPERT_ROLE_ORDER, MAX_SAFE_INTEGER, ServerVerifiedReceipt, TrustClass, WorkManifestV2, WorkerClaimEnvelope,
)
from .dag_graph import CAPTURES, CampaignGraph, Node, TARGETS, stage3_joins, stage_of, tier_node
from .dag_protocol import RETRYABLE, FailureClass, HostYield, JobState, ResourceReq, SubmissionRecord, check, placement_limits
from .dag_worker_telemetry import WorkerTelemetry
from .dag_reconciler import ControllerLedger, Reconciler, _request_file, require_share, storage_claims
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .pact_campaign_io import (
    HOST_ROLE, admitted_host, host_fleet, host_needs, INDEX, RESOURCE_EXIT, SPARK_PLACEMENT, WIRE_PLACEMENT, campaign_json, campaign_label, campaign_solve_json, pin, pinned_bytes, read_pin, require,
    INTERNAL_PIN_KEYS, TEACHER_REFERENCE_MODES as TEACHER_MODES, owns_lookup, resource_refusal, shard_suffix, verify_pin, write,
)
from .pact_campaign_jobs import capture_draw, capture_groups, capture_ready_records, distributed_options, held_reads
from .pact_campaign_jobs import is_streamed_teacher, teacher_mode as _teacher_mode
from .pact_campaign_jobs import CAPTURE_GROUP_SCHEMA, CAPTURE_READY_SCHEMA, _place_shard, capture_owners, join_wire_catalog, wire_catalog_records, world_size
from .fleet_defaults import BUILTIN_FLEET
from .io_engine import ordered_map
from .staged_manifest import decode_document, publish_staged_json, read_document

SCHEMA = "prismaquant.pact_campaign.v1"
SECTIONS = dict(plan="plan", draw="capture", measurement="canary", cases="price",
                selection="stage4", package="package", execution="plan")
RECORDS = Path("/mnt/shared/prismaquant/campaigns")
LEDGER = Path.home() / ".local/state/prismaquant/controller.sqlite3"
GPU = {"capture-routes", "capture", "capture-mtp", "wire-mtp", "wire", "stage1", "measure", "stage4"}
# export-stage4 runs the export-arm worker for a Stage 4 arm whose recipe does not pin a checkpoint.
EXPORT_ARMS = {"export-arm", "export-stage4"}
EXPORT = {"wire-embedding", *EXPORT_ARMS}
OPERATIONS = {"measure": "stage2", "capture": "capture-hessians", "capture-mtp": "capture-mtp-hessians", "wire": "wire-shard",
              "export-stage4": "export-arm"}
JOINS = {"wire", "stage1", "stage2", "stage4"}
STAGE_HOURS = {"capture-routes": 6, "capture": 24, "capture-mtp": 6, "wire-mtp": 6, "wire-embedding": 6,
               "wire": 6, "stage1": 24, "export-arm": 6, "export-stage4": 6,
               "measure": 6, "stage4": 12, "price": 2, "solve": 6, "select": 2, "package": 6, "verify": 6}
# Heavy CPU rows get one dl380g10 NUMA slot unless the recipe sets cores. The worker sizes its threads from it.
CPU_STAGES = {"price", "solve", "report", *EXPORT_ARMS}
DEFAULT_CPU_CORES = 10
# A finished job wakes the controller. This bound covers a lost event, a foreign lease and a change of free space.
RECONCILE_FALLBACK_S = 15
# The controller writes these request keys. A recipe that names one could pass a recipe off as a roster or tier source.
CONTROLLER_KEYS = {"roster_kind", "tiers", "tier_sources", "default_tier", "arm_tiers"}


# These stages write absolute references. Keep their private version paths stable.
FAMILIES = {family.SCHEMA: family for family in (pqx_dsv41_dag, g3_dag)}
ALL_TARGETS = (*TARGETS, *(target for family in FAMILIES.values() for target in family.TARGETS))
PRIVATE = (GPU - {"measure"}) | EXPORT | pqx_dsv41_dag.STAGES | g3_dag.STAGES | {"federated_collect"}
PILOT_SOLVE = "trusted_dsv41_solve"
FALLBACK = VolunteerRoute.ROUTE_TRUSTED_FLUX_FALLBACK


# G3 and release trees use content digests. Only releases are sealed. Other stages use paths and sizes.
RELEASE = {"package", "verify"}


def _campaign_tree(root, stage, *, sync=False, seal=False):
    if stage in g3_dag.STAGES:
        return artifact_tree_sha256(root, sync=sync)
    if stage in RELEASE:
        return artifact_tree_sha256(root, sync=sync, seal=seal, hash_files=rs_hash_files_parallel)
    return artifact_tree_fingerprint(root, sync=sync)


class CampaignStore:
    @staticmethod
    def publish_request(root, request, digest):
        publish_atomic(root, codec.encoded(request), name="request.json", sha256=digest)

    @staticmethod
    def verify(bound, record, accept, *, install):
        directory = bound.root / str(record.attempt)
        receipt = campaign_json(read_document(directory / "completion.json", 4096)[0])
        check.require(receipt["request"] == bound.digest and receipt["key"] == bound.spec.node_key
                      and receipt["attempt"] == record.attempt, "worker result belongs to another request")
        expected = check.sha256(receipt["tree"], where="output digest")
        output = directory / "result"
        tree = partial(_campaign_tree, stage=bound.spec.operation)
        if install and bound.spec.operation not in PRIVATE:
            ArtifactStore(directory).install(directory / "stage", "result", expected,
                                             rename_new_at=rename_new_at, hash_tree=tree)
        else:
            check.require(tree(output, seal=install) == expected, "output tree changed")
            check.require(bound.spec.operation not in RELEASE or _release_tree_sealed(output), "release tree is writable")
        spec = bound.request["spec"]
        if bound.spec.operation in pqx_dsv41_dag.STAGES:
            spec = pqx_dsv41_dag.attempt_spec(bound.request)
            pqx_dsv41_dag.check_final_memory(receipt["memory"], spec["budget"], bound.final_cgroup_peak)
        outputs = dict(accept(bound.spec.operation, spec, output))
        check.require(outputs, "empty stage acceptance")
        check.require(outputs.keys().isdisjoint({"tree", "@result"}), "reserved output role")
        for role, ref in outputs.items():
            check.string(role, where="output role")
            path = Path(ref["path"])
            check.require(path.is_absolute() and path.is_relative_to(output) and path.resolve() == path
                          and SourceFence.capture(path).sha256 == ref["sha256"], f"invalid {role} output")
        return outputs | {"tree": dict(path=str(output), sha256=expected)}


def _release_tree_sealed(root):
    """The controller installs a release tree with no write bit on any directory or file."""
    return all(not os.lstat(path).st_mode & 0o222 for path in (root, *root.rglob("*")))


def _file(path):
    return dict(path=str(path), sha256=SourceFence.capture(path).sha256)


def _doc(ref):
    return read_pin(Path("/"), ref)


def _resolve_pins(value, base):
    if isinstance(value, list):
        return [_resolve_pins(v, base) for v in value]
    if not isinstance(value, dict):
        return value
    if "path" in value and "sha256" in value:
        path = (base / value["path"]).resolve(strict=True)
        require(_file(path)["sha256"] == value["sha256"], f"SHA-256 mismatch for {path}")
        return value | dict(path=str(path))
    if value.keys() in INTERNAL_PIN_KEYS:  # Preflight and workers read an internal pin at this one absolute path.
        return value | dict(path=str(verify_pin(base, value).resolve(strict=True)))
    return {k: _resolve_pins(v, base) for k, v in value.items()}


def _recipe(spec, until):
    raw = spec.read_bytes()
    recipe = campaign_json(raw)
    require(isinstance(recipe, dict) and recipe["schema"] == SCHEMA and recipe.keys() <= {*SECTIONS, "package_pin", "schema"},
            "unknown campaign schema or section")
    if TARGETS.index(until) >= TARGETS.index("package"):
        require(("package" in recipe) != ("package_pin" in recipe), "supply exactly one package or package_pin")
    docs = {}
    for name, first in SECTIONS.items():
        if TARGETS.index(first) > TARGETS.index(until):
            continue
        ref = recipe["package_pin"] if name == "package" and "package_pin" in recipe else recipe[name]
        require(isinstance(ref, dict) and ref.keys() == {"path", "sha256"}, f"{name} must be a file pin")
        data = pinned_bytes(spec.parent, ref)
        parsed = campaign_solve_json(data) if name == "cases" else campaign_json(data)
        if name == "cases" and "tiers" in parsed:
            _exact_tiers(parsed, data)
        require(isinstance(parsed, dict) and parsed, f"empty {name} document")
        section_path = (spec.parent / ref["path"]).resolve(strict=True)
        base = section_path.parent
        docs[name] = _resolve_pins(parsed, base)
        if name == "plan":
            docs[name]["model"] = str((base / parsed["model"]).resolve())
            if "ep_size" in parsed:
                docs[name].setdefault("expert_parallel", docs[name].pop("ep_size"))
            require("tensor_parallel" in parsed, "missing tensor_parallel")
            world_size(docs[name], parsed)
        if name == "package":
            complete = all("prices" in v and "summary" in v for v in parsed.get("variants", {}).values())
            if "package_pin" in recipe or "variant" not in parsed and complete:
                del docs["package"]
                docs["package_pin"] = dict(ref, path=str(section_path))
            else:
                for arm in docs["package"].get("exports", ()):
                    arm["checkpoint"] = str((base / arm["checkpoint"]).resolve())
                if (mtp := docs["package"].get("mtp_source")) is not None:
                    directory = mtp["directory"]
                    require(isinstance(directory, str) and directory, "invalid MTP source directory")
                    mtp["directory"] = str(base / directory)
    if "measurement" in docs:
        policy = docs["measurement"]
        world_size(docs["plan"], policy, *(policy.get(k, {}) for k in ("export", "measure", "join")))
        arm = check.mapping(policy["arms"], where="arms")[policy["canary"]]
        require(policy.get("observations", {}).keys() <= policy["arms"].keys(), "unknown observation arm")
        require(arm["layout"] == "uniform" and len(set(arm["pattern"])) == 1, "need a uniform canary")
        for name, pattern in policy["arms"].items():
            campaign_label(name)
            require(pattern["layout"] in ("uniform", "blocked", "alternating") and pattern["pattern"],
                    f"invalid placement for {name}")
            check.integer(pattern["run_length"], where="run_length", minimum=1)
    if "selection" in docs:
        require(not CONTROLLER_KEYS & docs["selection"].get("select", {}).keys(), "controller key in selection.select")
    if "cases" in docs:
        for tier in _tiers(docs["cases"]).values():
            require(not CONTROLLER_KEYS & (tier.keys() | tier.get("price", {}).keys() | tier.get("report", {}).keys()),
                    "controller key in a cases document")
            require(tier["cases"], "no requested cases")
            for name, case in tier["cases"].items():
                campaign_label(name)
                require(case["objective"] in ("workload_ms", "decode_ms", "prefill_ms"), "unsupported objective")
    return raw, docs


def _tiers(cases):
    """Map each Stage 3 tier to its solve document. An untiered document is the one tier ``None``."""
    return cases["tiers"] if "tiers" in cases else {None: cases}


def _arm_tiers(docs):
    """The tier of each Stage 4 student, or None for an untiered campaign."""
    cases = docs.get("cases", {})
    if None in _tiers(cases):
        return None
    return {campaign_label(n): item.get("tier", cases["default_tier"])
            for n, item in docs["selection"]["stage4"]["arms"].items() if item["kind"] != "teacher"}


def _selected_tier(selection, declared):
    """Return the selected arm's tier. The selection must record exactly the declared Stage 4 tiers."""
    if declared is None:
        require(not selection.keys() & {"selected_tier", "arm_tiers"}, "untiered selection names a tier")
        return None
    tiers, tier = selection.get("arm_tiers"), selection.get("selected_tier")
    require(tiers == declared and tier is not None and tier == tiers.get(selection["selected"]["label"]),
            "selection tiers differ from the declared Stage 4 roster")
    return tier


def _roster_join(stage, request):
    """True only for a join that records the accepted outputs of its parents: a tier join or the Stage 4 roster."""
    if stage in ("price", "solve", "report"):
        return request.keys() == {"roster_kind", "tiers"} and request["roster_kind"] == "tiers"
    return stage == "stage4" and request.keys() in ({"teacher", "arms"}, {"teacher", "arms", "arm_tiers"})


def _joined_solve(request):
    return request.keys() == {"solve", "case_summaries"}


def _stage3_outputs(docs, parents, stage, tier=None):
    """The accepted outputs of one tier's price, solve or report row. A tiered consumer reads them from the join."""
    if None in _tiers(docs.get("cases", {})):
        return _one(parents, stage)
    tiers = _doc(parents[stage]["roster"])["tiers"]
    require(tier in tiers, f"unknown tier {tier}")
    return tiers[tier]


def _exact_tiers(cases, raw):
    """Check a tiered cases document and keep each balanced policy decimal exact, as ``campaign_solve_json`` does."""
    from .commingling_receipt import exact_receipt_json

    tiers = check.mapping(cases["tiers"], where="tiers")
    require(tiers and cases.keys() == {"tiers", "default_tier"} and cases["default_tier"] in tiers
            and all("." not in campaign_label(t) for t in tiers), "tiered cases need dot-free tiers and a default_tier")
    exact = exact_receipt_json(raw)["tiers"]
    for tier, doc in tiers.items():
        for name, case in check.mapping(doc.get("cases", {}), where="cases").items():
            for key, value in (case.get("balanced_selection") or {}).items():
                if isinstance(value, float):
                    case["balanced_selection"][key] = str(exact[tier]["cases"][name]["balanced_selection"][key])


def _time_limits(layer):
    if "walltime_s" in layer and "ttl_s" not in layer:
        return layer | {"ttl_s": layer["walltime_s"]}
    if "ttl_s" in layer and "walltime_s" not in layer:
        return layer | {"walltime_s": layer["ttl_s"]}
    return layer


def _row_placement(overrides, name, inventory):
    """The explicit placement of a GPU row, or None. A row's own key always counts.

    A stage-wide key also places the CPU join of the stage. If it names only hosts without a GPU, it belongs to that join.
    """
    stage = stage_of(name)
    if name != stage and "placement" in overrides.get(name, {}):
        return overrides[name]["placement"]
    placement = overrides.get(stage, {}).get("placement")
    if placement is not None and stage in JOINS:
        capacity = inventory or dag_flux_backend._CAPACITY
        if not any(capacity[h].gpus for h in dag_flux_backend.worker_hosts(ResourceReq(placement=placement), inventory=inventory)):
            return None
    return placement


def _stage_resources(profile, name, placement=None, allowed_hosts=None, *, nodes=1, duration=None, join=None, capacities=None,
                     fleet=BUILTIN_FLEET, needs=None):
    """``fleet`` states which hosts are qualified for the role of this stage. ``needs`` are the stage's image and kernel.

    ``device_memory_gib`` states the device footprint of a stage. A discrete added host needs it, except for a wire or
    planned Stage 1 row: their planners already compared each peak with the measured memory.
    """
    stage = stage_of(name)
    join = name in JOINS if join is None else join
    overrides = profile.get("stages", {})
    common = _time_limits(profile["resources"])
    if stage == "select" and placement is not None:
        common = common | {"placement": placement}
    specific = _time_limits(overrides.get(stage, {})) | _time_limits(overrides.get(name, {}))
    values = common | specific
    footprint = values.pop("device_memory_gib", None)
    footprint = None if footprint is None else check.integer(footprint, where="device_memory_gib", minimum=1) << 30
    role = HOST_ROLE.get(stage)
    role_hosts = SPARK_PLACEMENT["allowed_hosts"] if role is None else fleet.names(
        role, platform="aarch64-cuda" if role == "encode" else None, **(needs or {}))
    spark_hosts = [h.host for h in fleet.hosts if "gb10" in h.exclusive_pools]
    inventory = None if fleet is BUILTIN_FLEET else dag_flux_backend.fleet_capacity(fleet)
    if join:
        if stage in GPU:
            # Only placement carries over from a GPU row to its CPU join. An added host takes no CPU job.
            pool = values.get("placement", "portable")
            added = isinstance(pool, str) and pool.startswith("host:") and any(h not in BUILTIN_FLEET for h in pool[5:].split(","))
            values = dict(common, placement="portable" if added else pool)
            values.pop("device_memory_gib", None)
        values.update(_time_limits(overrides.get(f"join-{name}", {})))
        values.update(gpus=0, exclusive=None)
    elif stage in {"price", "solve", "report", "select"}:
        values.setdefault("gpus", 0)
        require(values["gpus"] == 0, f"{stage} does not use a GPU")
        values.setdefault("placement", "x86_64")
    elif stage in GPU or placement:
        values.setdefault("gpus", 1)
        require(values["gpus"] == 1, f"{stage} requires one device")
        if placement == "gpu":
            requested = values.get("eligible_hosts") or allowed_hosts
            require(all(h in fleet for h in requested), "unknown eligible wire host")
            hosts = tuple(h for h in requested if h in allowed_hosts)
            require(hosts, "no eligible wire producer")
            explicit = _row_placement(overrides, name, inventory)
            values.update(eligible_hosts=hosts, placement=explicit or placement)
            if str(common.get("placement")).startswith("host:") and explicit is None:
                values["placement"] = common["placement"]
            target = values["placement"]
            candidates = target[5:].split(",") if str(target).startswith("host:") else hosts
            if ("exclusive" not in specific and values.get("exclusive") == "gb10"
                    and any(h not in spark_hosts for h in candidates)):
                values["exclusive"] = None
        elif placement:
            values["placement"] = _row_placement(overrides, name, inventory) or placement
            if str(placement).startswith("host:") and values["placement"] != placement:
                # The Stage 1 plan sized this row for its host. An override can only name a pool that holds this host.
                pool = dag_flux_backend.worker_hosts(ResourceReq(gpus=1, placement=values["placement"]), inventory=inventory)
                require(placement[5:] in pool, f"{name}: placement {values['placement']} excludes its planned host {placement[5:]}")
                values["placement"] = placement
    host = values.get("placement")
    if stage in ("measure", "stage4") and not join and nodes > 1:
        # Every rank needs the role itself, a place in the exclusive pool and a multi-node launcher.
        role_hosts = [h.host for h in fleet.hosts if h.host in role_hosts and h.host in spark_hosts and not h.host_only]
        require(nodes <= len(role_hosts) and not str(host).startswith("host:"),
                f"{name} needs {nodes} eligible Spark hosts")
        require(values.setdefault("exclusive", "gb10") == "gb10" and values.setdefault("nodes", nodes) == nodes,
                f"{name} needs an exclusive gb10 pool with {nodes} nodes")
    else:
        require(values.get("nodes", 1) == 1, f"{name} needs one node")
    if values.get("exclusive") == "gb10" and isinstance(host, str) and host.startswith("host:"):
        if host[5:] in spark_hosts:
            values["exclusive"] = host[5:]
        elif stage == "wire" and placement and placement != "gpu":
            # The GB10 lease applies only to Spark wire producers.
            values["exclusive"] = None
    if values.get("gpus"):
        native = stage == "wire" or all(h.platform.startswith("aarch64") for h in fleet.hosts if h.host in role_hosts)
        values.setdefault("placement", "aarch64" if native else "gpu")
    if stage == "measure":
        values.setdefault("cores", 5)
        require(values["cores"] == 5, "Stage 2 requires five cores")
    if stage in EXPORT:
        values.setdefault("placement", "x86_64")
    if stage in CPU_STAGES and not join and not values.get("gpus"):
        largest = dag_flux_backend.largest_worker_cores(ResourceReq.from_dict(values | {"cores": 1}), capacities, inventory)
        values.setdefault("cores", min(DEFAULT_CPU_CORES, largest))
    seconds = 3600 if join else 3600 * STAGE_HOURS.get(stage, 1)
    values.setdefault("walltime_s", seconds)
    values.setdefault("ttl_s", seconds)
    values.setdefault("estimated_duration_s", duration or seconds)
    require(values["estimated_duration_s"] is not None, "missing estimated_duration_s")
    req = ResourceReq.from_dict(values)
    if req.gpus and allowed_hosts is None and (stage != "wire" or inventory):
        allowed_hosts = role_hosts
    if inventory and req.gpus:
        # The scheduler's memory is a claim. Compare each added host's measured memory with the request.
        planned = 0 if stage == "wire" or stage == "stage1" and str(placement).startswith("host:") else None
        short = {h.host: h.shortage(req.memory_gib << 30, planned if footprint is None else footprint)
                 for h in fleet.hosts if h.host not in BUILTIN_FLEET and h.host in allowed_hosts}
        short = {h: reason for h, reason in short.items() if reason}
        named = req.placement[5:].split(",") if req.placement.startswith("host:") else req.eligible_hosts
        require(not named or not short.keys() >= {*named}, f"{name}: {'; '.join(short.get(h, '') for h in named)}")
        allowed_hosts = [h for h in allowed_hosts if h not in short]
        req = replace(req, eligible_hosts=tuple(h for h in req.eligible_hosts if h not in short))
    if req.gpus or req.exclusive or allowed_hosts is not None:
        if inventory and allowed_hosts is not None and not req.eligible_hosts and not req.placement.startswith("host:"):
            # A pool can hold a host without this role. Name the qualified hosts, so that the scheduler sees only them.
            req = replace(req, eligible_hosts=tuple(h for h in inventory if h in allowed_hosts))
            require(req.eligible_hosts, f"no host is qualified for {stage}")
        hosts = dag_flux_backend.worker_hosts(req, inventory=inventory)
        require(allowed_hosts is None or set(hosts) <= set(allowed_hosts), f"{stage} placement differs from eligible workers")
        if placement == "gpu":
            req = replace(req, eligible_hosts=hosts)
    if inventory and not req.gpus:
        # An explicit pin passes the architecture pools, so check the resolved hosts.
        added = [h for h in dag_flux_backend.worker_hosts(req, inventory=inventory) if h not in BUILTIN_FLEET]
        require(not added, f"{name}: {', '.join(added)} takes only its measured GPU roles, and no CPU job")
    require(req.output_bytes > 0, f"missing byte claim for {stage}")
    return req


def _stage_pins(refs, *roles):
    return {role: refs[role] for role in roles}


def _solve_spec(cases, price):
    solve = {k: v for k, v in cases.items() if k not in ("price", "report")}
    return solve | _stage_pins(price, "schedule")


def _one(parents, stage):
    """The outputs of the one parent of a stage, such as ``price`` or the tier row ``price[fp8]``."""
    ref, = [refs for name, refs in parents.items() if stage_of(name) == stage]
    return ref


def _stage3_row(docs, name):
    """Return the tier, solve document and optional case of a Stage 3 row."""
    tiers = _tiers(docs["cases"])
    label = name.partition("[")[2].removesuffix("]")
    tier, case = (None, label) if None in tiers else label.partition(".")[::2]
    return tier, tiers[tier], case or None


def _placed(parents, arm, canary):
    """The planned placement of a measured arm and its absolute assignment pin."""
    placements = parents["uniform" if arm == canary else "placements"]["placements"]
    item = _doc(placements)[arm]
    return item, dict(item["assignment"], path=str(Path(placements["path"]).parent / item["assignment"]["path"]))


def _exported(export, plan):
    """The checkpoint pins that a measurement or Stage 4 arm reads from an accepted export."""
    manifest = export["manifest"]
    mounts = _stage_pins(export, "checkpoint_mounts") if "checkpoint_mounts" in export else {}
    # An export can pin an extra view even when the plan mounts the whole directory.
    shared = mounts and _doc(plan["plan_inputs"])["shared_files"]
    return dict(mounts, checkpoint="/pact-view/checkpoint" if shared else str(Path(manifest["path"]).parent),
                manifest_sha256=manifest["sha256"], export_binding=export["export_binding"])


def _solved_point(item, parents):
    """The frontier, proposal and assignment pins of a PACT arm's point in its accepted solve summary."""
    summary = _one(parents, "solve")["summary"]
    case = _doc(summary)["cases"][item["case"]]
    point = case["points"][item["point_id"]]
    pins = dict(frontier=case["frontier"], proposal=point["proposal"], assignment=point["assignment"])
    return {k: dict(ref, path=str(Path(summary["path"]).parent / ref["path"])) for k, ref in pins.items()}


def _export_assignment(docs, arm, parents):
    """The assignment that ``export-stage4`` exports: the pinned one, the endpoint's placement or the solved point's."""
    item = docs["selection"]["stage4"]["arms"][arm]
    if "assignment" in item:
        return item["assignment"]
    if item["kind"] == "uniform":
        return _placed(parents, item["uniform_endpoint"], docs["measurement"]["canary"])[1]
    return _solved_point(item, parents)["assignment"]


def _stage4_arm(name, item, policy, solve):
    """Refuse a Stage 4 arm that its GPU row could not serve. Return the parents of its CPU export, or None."""
    kind = item["kind"]
    # served_arm reads case and point_id for each PACT arm, and uniform_endpoint for each control.
    require(kind != "pact" or {"case", "point_id"} <= item.keys(), f"PACT Stage 4 arm {name} needs case and point_id")
    require(kind != "uniform" or "uniform_endpoint" in item, f"uniform Stage 4 arm {name} needs uniform_endpoint")
    if kind == "teacher" or "checkpoint" in item:
        return None
    if "assignment" in item:
        return ()
    if kind == "uniform":
        endpoint = item["uniform_endpoint"]
        require(endpoint in policy.get("arms", {}), f"unknown uniform endpoint {endpoint}")
        return ("uniform" if endpoint == policy["canary"] else "placements",)
    return (solve,)


def _draw_inputs(draw):
    return {k: v for k, v in draw.items() if k not in GPU | {"wire-embedding"}}


def _launch_options(docs, stage):
    """The recipe section whose ``environment`` and ``image`` a stage puts into its request."""
    if stage == "stage4":
        return docs["selection"]["stage4"]
    if stage in (*EXPORT_ARMS, "measure"):
        return docs.get("measurement", {}).get("measure" if stage == "measure" else "export", {})
    return docs.get("draw", {}).get(stage, {})


def _draw_token_scope(draw):
    scopes = {name: src["token_scope"] for name, src in (
        ("draw", draw),
        ("capture", draw.get("capture", {}).get("measurement", {})),
        ("stage1", draw.get("stage1", {}).get("measurement", {})),
    ) if isinstance(src, dict) and "token_scope" in src}
    require(all(type(v) is str for v in scopes.values()) and len(set(scopes.values())) <= 1,
            f"conflicting token_scope across {sorted(scopes)}")
    return next(iter(scopes.values()), None)


def _draw_options(draw, stage):
    options = draw.get(stage, {})
    if stage == "wire" and "tail_experts_per_shard" in draw.get("stage1", {}):
        options = {"tail_experts_per_shard": draw["stage1"]["tail_experts_per_shard"]} | options
    elif stage == "stage1":
        options = {k: draw["wire"][k] for k in ("experts_per_shard", "tail_experts_per_shard") if k in draw["wire"]} | options
    if stage in ("capture", "stage1") and (scope := _draw_token_scope(draw)) is not None:
        measurement = options.get("measurement", {})
        if stage == "stage1" or (isinstance(measurement, dict) and measurement.get("capture_hout_diag")):
            options = options | {"measurement": {"token_scope": scope} | measurement}
    return options


def _shard_pins(parents):
    shards = {}
    for refs in parents.values():
        for role, ref in refs.items():
            if role.startswith("shard/"):
                suffix = role[6:]
                require(suffix not in shards, f"duplicate shard {suffix}")
                shards[suffix] = ref
    require(shards, "empty shard roster")
    return shards


def _serving_request(docs, request):
    if "distributed" in docs.get("execution", {}):
        plan = docs["plan"]
        arm, = request["arms"].values()
        if is_streamed_teacher(arm, request["measurement"], plan):
            return request
        request["distributed"] = distributed_options(docs["execution"]["distributed"],
                                                     plan.get("expert_parallel", 1), degree=world_size(plan))
    return request


def _row_blocks(row):
    return {part["block"] for part in row["inputs"].get("shards", [row["inputs"]])}


def _capture_ready(name, parents, blocks=None):
    """Bind a consumer to the readiness records of its grouped captures: those of its own blocks, or all owners."""
    ready = {}
    for stage in CAPTURES:
        held = {role[6:]: ref for role, ref in parents.get(stage, {}).items() if role.startswith("ready/")}
        if held and blocks is not None:
            # A route record exists only for a routed stack. The body capture must cover every block.
            require(stage != "capture" or blocks <= held.keys(), f"{name}: an owner has no capture readiness record")
            held = {owner: held[owner] for owner in sorted(blocks & held.keys())}
        if held:
            ready[stage] = held
    return dict(capture_ready=ready) if ready else {}


def _prepare(docs, name, parents, row=None):
    stage, _, suffix = name.partition("[")
    arm = suffix.removesuffix("]")
    if stage == "plan":
        return docs["plan"]
    plan = _stage_pins(parents["plan"], "plan_inputs", "topology") if "plan" in parents else {}
    measurement = docs.get("measurement", {})
    canary = measurement.get("canary")
    cases = docs.get("cases", {})
    if stage in ("uniform", "placements"):
        patterns = measurement["arms"]
        if stage == "uniform":
            return plan | dict(arms={canary: patterns[canary]})
        return plan | dict(arms=patterns, execution_order=parents["canary"]["execution_order"])
    if stage in ("price", "solve", "report"):
        tiers = _tiers(cases)
        if name == stage and None not in tiers:
            # A tiered join records every tier's outputs. Selection and packaging read each tier from it.
            return dict(roster_kind="tiers", tiers={tier: parents[tier_node(stage, tier)] for tier in tiers})
        tier, cases, case = _stage3_row(docs, name)
    if stage == "price":
        return cases["price"] | plan | dict(sensitivity=_doc(parents["stage1"]["sensitivity"]))
    if stage == "solve":
        if case:
            cases = cases | {"cases": {case: cases["cases"][case]}}
        request = _solve_spec(cases, _one(parents, "price"))
        if case or len(cases["cases"]) == 1:
            return request
        # Join one solve row per case. The join reads each accepted case summary pin and writes the full summary.
        return dict(solve=request, case_summaries={c: parents[tier_node("solve", tier, c)]["summary"] for c in cases["cases"]})
    if stage == "report":
        return cases["report"] | dict(prices=_one(parents, "price")["prices"], solved=_one(parents, "solve")["summary"])
    if stage == "select":
        tiers, default = _tiers(cases), cases.get("default_tier")
        sources = {t: dict(prices=_stage3_outputs(docs, parents, "price", t)["prices"],
                           frontier_summary=_stage3_outputs(docs, parents, "solve", t)["summary"]) for t in tiers}
        request = docs["selection"]["select"] | dict(scope=parents["stage2"]["scope"]) | sources[default]
        if None not in tiers:  # Each arm is checked against its own tier's prices and frontier.
            request |= dict(default_tier=default, tier_sources=sources)
        return request | _doc(parents["stage4"]["roster"])
    if name in ("wire", "stage1"):
        shards = _shard_pins(parents)
        if "wire-embedding" in parents:
            plan["embedding_wire"] = parents["wire-embedding"]["embedding_wire"]
        if "source_files" in docs["draw"]:
            plan["source_files"] = docs["draw"]["source_files"]
        if name == "stage1" and "sequence_batch" in docs["draw"].get("stage1", {}).get("measurement", {}):
            plan["sequence_batch"] = docs["draw"]["stage1"]["measurement"]["sequence_batch"]
        return plan | dict(shards=shards if name == "wire" else list(shards.values()))
    if name == "stage4":
        teacher, = [v["arm"] for v in parents.values() if "teacher_logits" in v]
        roster = dict(teacher=teacher, arms=[v["arm"] for v in parents.values() if "arm" in v and "teacher_logits" not in v])
        if (tiers := _arm_tiers(docs)) is not None:
            roster["arm_tiers"] = tiers
        return roster
    if stage == "package":
        require(("package_pin" in docs) != ("package" in docs), "supply exactly one package or package_pin")
        selection = parents["select"]["selection"]
        # A tiered package reads the tier of the selected arm.
        declared = _arm_tiers(docs)
        tier = None if declared is None else _selected_tier(_doc(selection), declared)
        request = plan | dict(selection=selection, report=_stage3_outputs(docs, parents, "report", tier)["summary"])
        if "package_pin" in docs:
            return request | dict(package=docs["package_pin"])
        return request | dict(template=docs["package"], prices=_stage3_outputs(docs, parents, "price", tier)["prices"],
                              solved=_stage3_outputs(docs, parents, "solve", tier)["summary"], catalog=parents["stage1"]["catalog"])
    if stage == "verify":
        packaged = parents["package"]
        package = packaged["package"] if "package" in packaged else docs["package_pin"]
        return dict(package=package, revisions=packaged["tree"])

    draw = docs["draw"]
    common = _draw_inputs(draw)
    if "capture-routes" in parents:
        common.update(_stage_pins(parents["capture-routes"], "route_capture", "routing_traces"))
    if stage in ("canary", "stage2"):
        roster = [canary] if stage == "canary" else list(measurement["arms"])
        ranks = range(world_size(_doc(plan["plan_inputs"])))
        arms = {}
        for label in roster:
            measured = parents[f"measure[{label}]"]
            arms[label] = _stage_pins(parents[f"export-arm[{label}]"], "manifest", "export_binding") | dict(
                purpose=stage, census=[measured[f"census/{r}"] for r in ranks],
                trials=[measured[f"trials/{r}"] for r in ranks])
        join = measurement.get("join", {}) | common
        if stage == "canary":
            join.pop("affine_latency", None)
        return join | plan | dict(
            catalog=parents["wire" if stage == "canary" else "stage1"]["catalog"], arms=arms,
            execution_order=parents[f"measure[{canary}]"]["execution_order"])
    if stage == "stage4":
        options = docs["selection"]["stage4"]
        item = options["arms"][arm]
        # The teacher binds only the plan and the draw. Each student binds it to the Stage 2 scope.
        fields = options.get("measurement", {}) | common
        require("prices" not in fields and "prices" not in item, "Stage 4 prices come from the price node")
        if item["kind"] != "teacher":
            fields |= _stage_pins(parents["stage2"], "scope", "receipt") | dict(prices=_one(parents, "price")["prices"])
            logits, = [v["teacher_logits"] for v in parents.values() if "teacher_logits" in v]
            require(item.get("teacher_logits", logits) == logits, "different Stage 4 teacher")
            item, source = item | dict(teacher_logits=logits), {}
            if item["kind"] == "pact":
                # served_arm reads the frontier and proposal. Each pin that the arm names must be its solved point's.
                solved = _solved_point(item, parents)
                require(all(item.get(k, ref)["sha256"] == ref["sha256"] for k, ref in solved.items()),
                        f"Stage 4 arm pins differ from the solved point of {arm}")
                source = dict(frontier=solved["frontier"], proposal=solved["proposal"])
            if (export := parents.get(f"export-stage4[{arm}]")) is not None:
                exported = dict(assignment=_export_assignment(docs, arm, parents)) | _exported(export, plan)
                require(all(item.get(k, v) == v for k, v in exported.items()), "Stage 4 arm pins differ from its export")
                source |= exported
            item = item | source
        return _serving_request(docs, options | plan | dict(arms={arm: item}, measurement=fields))
    if stage in ("wire-mtp", *EXPORT_ARMS) and "capture-mtp" in parents:
        mtp = parents["capture-mtp"]
        common.update({k: mtp[k] for k in ("mtp_hessian_reference", "mtp_hout_diags") if k in mtp})
        if stage in EXPORT_ARMS:
            common["mtp_wires"] = parents["wire-mtp"]["mtp_wires"]
    if stage == "stage1" and "wire-embedding" in parents:
        common["embedding_wire"] = parents["wire-embedding"]["embedding_wire"]
    if stage in ("wire", "stage1", *EXPORT_ARMS):
        capture = parents["capture"]
        common["hessian_reference"] = capture["hessian_reference"]
        if "hout_diags" in capture:
            common["hout_diags"] = capture["hout_diags"]
    if stage in (*EXPORT_ARMS, "measure"):
        if stage == "export-stage4":
            assignment = _export_assignment(docs, arm, parents)
        else:
            item, assignment = _placed(parents, arm, canary)
        if stage in EXPORT_ARMS:
            common.update(catalog=parents["wire"]["catalog"])
            item = {}
        else:
            item.update(_exported(parents[f"export-arm[{arm}]"], plan))
        config = measurement.get("export" if stage in EXPORT_ARMS else "measure", {})
        launch = {k: config[k] for k in ("environment", "image", "built_extensions", "cached_producer_commit") if k in config}
        options = {k: v for k, v in config.items() if k not in launch}
        request = plan | launch | dict(measurement=options | common, arms={arm: item | dict(assignment=assignment)})
        if stage == "measure":
            request["observation"] = measurement.get("observations", {}).get(arm)
            return _serving_request(docs, request)
        return request
    options = _draw_options(draw, stage)
    if stage in CAPTURES and "sequence_groups" in options:
        request = {k: v for k, v in options.items() if k != "sequence_groups"} | plan | dict(
            measurement=options.get("measurement", {}) | common)
        if row:
            request["measurement"]["sequence_group"] = row | dict(draw=capture_draw(request, Path("/")))
            return request | _capture_ready(name, parents)
        return request | dict(groups=[refs["group"] for refs in parents.values() if "group" in refs])
    if row:
        plan["row"] = row
    plan |= _capture_ready(name, parents, row and _row_blocks(row))
    return options | plan | dict(measurement=options.get("measurement", {}) | common)


def _bind_eligibility(documents, inner, platforms=None):
    """An attempt on an added host names this host, pins the document that admits it and takes its platform.

    The logical request does not change, so an appended document never invalidates an accepted node.
    """
    def bind(request, chosen):
        request = inner(request, chosen) if inner else request
        for host in sorted(documents.keys() & set(chosen)):
            spec = request["spec"]
            spec.update(host_eligibility=documents[host], qualified_host=host)
            if inner is None and "row" in spec:
                spec["row"] = _place_shard(spec["row"], platforms[host], host)
        return request
    return bind


def _check_worker_inputs(stage, spec):
    """Check the host and the capture readiness records of this attempt before its container starts."""
    if "host_eligibility" in spec:
        host = socket.gethostname().split(".")[0]
        require(spec.get("qualified_host", host) == host, f"{host} is not the qualified host of this attempt")
        admitted_host(_doc(spec["plan_inputs"]), spec | dict(qualified_host=host), stage, platform=spec.get("row", {}).get("platform"))
    held = spec.pop("capture_ready", {})
    require("capture" not in held or "row" not in spec or held["capture"].keys() == _row_blocks(spec["row"]),
            "the capture readiness records do not cover this shard")
    for capture, owners in held.items():
        for owner, ref in owners.items():
            ready = _doc(ref)
            require(ready["schema"] == CAPTURE_READY_SCHEMA and ready["operation"] == OPERATIONS.get(capture, capture)
                    and ready["owner"] == owner and ready["outputs"]
                    and all(spec["measurement"].get(k) == v for k, v in ready["outputs"].items()),
                    f"{owner}: the shard inputs differ from the capture readiness record")


def _worker_launcher(profile, fleet=BUILTIN_FLEET):
    paths = profile.get("python", sys.executable)
    launcher = ("-I", "-B", str(Path(__file__).resolve().parents[1] / "tools/pact_host_stage.py"), "run")
    if isinstance(paths, str):
        return check.absolute_posix_path(paths, where="execution.python"), *launcher
    paths = check.mapping(paths, where="execution.python")
    arch = {h: c.arch for h, c in dag_flux_backend.fleet_capacity(fleet).items()}
    allowed = {*arch, *arch.values(), "default"}
    if "federated" in profile:
        allowed.update({"federated", "federated-pull", *(h for h in paths if h.startswith("fed-"))})
    require(paths and paths.keys() <= allowed,
            "execution.python needs a nonempty map of hosts, architectures or default")
    for name, path in paths.items():
        check.absolute_posix_path(path, where=f"execution.python.{name}")
    return "/usr/bin/python3", *launcher, "--python-map", codec.text(paths)


@lru_cache(maxsize=1)
def _worker_checks(checkout, commit, runtime):
    """Keep successful host checks for one immutable checkout and runtime in this process."""
    return {}


def _preflight(graph, docs, backend, verified, *, map_fn=None):
    """Check each worker host once. ``map_fn(fn, hosts)`` can overlap the checks. Report the first fault in host order."""
    from .campaign_container_spec import worker_python

    paths = docs["execution"].get("python", sys.executable)
    capacities = backend.host_capacity() if hasattr(backend, "host_capacity") else None
    inventory = capacities or dag_flux_backend.fleet_capacity(_fleet(docs))
    compute = {}
    for name, node in graph.nodes.items():
        container = name not in JOINS and stage_of(name) not in g3_dag.STAGES and node.resource_req.gpus
        hosts = dag_flux_backend.worker_hosts(node.resource_req, capacities, inventory)
        for host in hosts:
            compute[host] = compute.get(host, False) or not container
    launcher = next((node.argv[:-2] for node in graph.nodes.values() if len(node.argv) > 2), None)
    if not launcher:
        launcher = _worker_launcher(docs["execution"], _fleet(docs))
    checks = []
    for host, host_compute in compute.items():
        if inventory[host].platform == "federated-pull":
            from .dag_federated_backend import pull_python
            python = pull_python(paths, host)
        else:
            python = worker_python(paths, host, inventory[host].arch)
        checks.append((host, python, "host" if host_compute else "container"))

    def probe(check):
        host, python, scope = check
        try:
            observed = backend.check_worker(host, (*launcher, "--check-worker", scope))
        except OSError as exc:
            raise ValueError(f"worker import failed on {host} for {python}: {exc}") from exc
        require(observed == f"{host} {python}", f"worker import failed on {host} for {python}: {observed!r}")
        return check

    done = [c for c in checks if verified.get(c[:2]) in ("host", c[2])]
    for host, _, _ in done if hasattr(backend, "check_shares") else ():
        backend.check_shares(host)  # A cached import proves nothing about the shares that this campaign declares.
    checks = [c for c in checks if c not in done]
    for host, python, scope in (map_fn or getattr(backend, "map_checks", map))(probe, checks):
        verified[host, python] = scope


def _fleet(docs, documents=None):
    return host_fleet(Path("/"), docs["execution"].get("host_eligibility"), documents=documents)


def _graph(docs, out, until, capacities=None, run_stage=None, *, family=None):
    """``run_stage`` is the campaign CLI. The checks of a probe campaign run its release solver."""
    profile = docs["execution"]
    documents = {}
    fleet = _fleet(docs, documents)
    launcher = _worker_launcher(profile, fleet)
    if family is g3_dag:
        return g3_dag.g3_graph(docs, out, until, capacities, fleet=fleet, documents=documents, launcher=launcher, store=CampaignStore)
    if family is pqx_dsv41_dag:
        return pqx_dsv41_dag.graph(docs, out, until, fleet, documents, launcher, CampaignStore, run_stage)
    if "distributed" in profile:
        distributed_options(profile["distributed"], docs["plan"].get("expert_parallel", 1), degree=world_size(docs["plan"]))
    revisions = check.mapping(profile.get("revisions", {}), where="execution.revisions")
    policy = docs.get("measurement", {})
    draw = docs.get("draw", {})
    routed = "capture-routes" in draw
    rows, row_parents, durations, dispatch, stage4_arms = {}, {}, {}, {}, {}
    candidates = {}  # The scheduling data of each wire row. It never enters a request, so it cannot change a node key.
    plan_digest, serving_nodes, streamed, embedding, mtp = None, 1, None, False, False
    stage3, default, joins = None, None, set(JOINS)
    if TARGETS.index(until) >= TARGETS.index("price"):
        stage3 = {tier: tuple(doc["cases"]) for tier, doc in _tiers(docs["cases"]).items()}
        default = docs["cases"].get("default_tier")
        joins |= stage3_joins(stage3)
    grouped = {s: draw[s]["sequence_groups"] for s in CAPTURES if isinstance(draw.get(s), dict) and "sequence_groups" in draw[s]}
    group_rows, plan = {}, None
    if TARGETS.index(until) >= TARGETS.index("wire") or grouped or fleet is not BUILTIN_FLEET:
        from .pact_campaign_plan import campaign_plan_documents
        plan, topology = campaign_plan_documents(docs["plan"], Path("/"))
        plan = campaign_json(codec.encoded(plan))
        plan_digest = codec.sha256(plan)
    for stage, count in grouped.items():
        from .pact_campaign_jobs import SEQUENCE_GROUP_OPERATIONS
        operation = OPERATIONS.get(stage, stage)
        require(operation in SEQUENCE_GROUP_OPERATIONS, f"the {operation} worker does not support sequence_groups")
        measurement = _draw_options(draw, stage).get("measurement", {}) | _draw_inputs(draw)
        group_rows[stage] = {f"{stage}[group-{g['index']}]": g
                             for g in capture_groups(operation, count, plan, measurement, Path("/"))}
        durations.update(dict.fromkeys(group_rows[stage], ceil(3600 * STAGE_HOURS[stage] / count)))
        joins.add(stage)
    if TARGETS.index(until) >= TARGETS.index("wire"):
        from .pact_campaign_jobs import shard_rows, wire_dispatch, wire_hosts
        # Without a routed stack there is no EP allocation. The canary reports the rank shortfall.
        if plan.get("expert_parallel", 1) == 1 or plan.get("stacks"):
            serving_nodes = world_size(plan)
        embedding = "wire-embedding" in draw
        mtp = "capture-mtp" in draw
        require(not embedding or "formats" in plan.get("embedding", {}), "wire-embedding needs a dynamic embedding")
        require(mtp == ("wire-mtp" in draw) and (not mtp or plan.get("mtp_plan")), "incomplete MTP draw or plan")
        wire_rows = {}
        for stage in ("wire", "stage1"):
            options = _draw_options(draw, stage)
            spec = dict(options, stage="wire-shard" if stage == "wire" else stage,
                        plan_inputs=dict(sha256=plan_digest), topology=dict(sha256=plan["topology_sha256"]),
                        measurement=options.get("measurement", {}) | _draw_inputs(draw))
            rows[stage], work = {}, {}
            for row in shard_rows(spec, Path("/"), plan, topology, scheduled=True, fleet=fleet):
                name = f"{stage}[{row['name']}]"
                require(name not in rows[stage], "duplicate job row")
                if "duration" in row:
                    durations[name] = row.pop("duration")
                else:
                    work[name] = row.pop("work")
                inputs = row["inputs"]
                parts = inputs.get("shards", [inputs])
                suffixes = [shard_suffix(s) for s in parts]
                if stage == "wire":
                    for suffix in suffixes:
                        require(suffix not in wire_rows, f"duplicate wire suffix {suffix}")
                        wire_rows[suffix] = name
                    if "eligible" in row:
                        eligible = row.pop("eligible")
                        dispatch[name] = wire_dispatch(eligible, row.pop("moe_peak"), wire_hosts(fleet, eligible, plan, spec))
                        candidates[name] = dict(placement="gpu", allowed_hosts=[h for group in eligible.values() for h in group])
                else:
                    require(set(suffixes) <= wire_rows.keys(), f"{name} missing wire suffix")
                    deps = ["plan", "capture-routes", "capture"] if routed else ["plan", "capture"]
                    deps.extend(dict.fromkeys(wire_rows[s] for s in suffixes))
                    if embedding and any(owns_lookup(topology, part) for part in parts):
                        deps.append("wire-embedding")
                    row_parents[name] = tuple(deps)
                rows[stage][name] = row
            require(rows[stage], f"empty {stage} roster")
            total = sum(work.values())
            for name, cost in work.items():
                durations[name] = (3600 * STAGE_HOURS[stage] * cost + total - 1) // total
            if until in ("wire", "canary"):
                break
    if TARGETS.index(until) >= TARGETS.index("stage4"):
        arms = docs["selection"]["stage4"]["arms"]
        teachers = [n for n, arm in arms.items() if arm["kind"] == "teacher"]
        require(len(teachers) == 1 and {arm["kind"] for arm in arms.values()} == {"teacher", "uniform", "pact"},
                "need teacher, control and candidate")
        # Each student scores against the teacher's reference, so every arm resolves to the same mode.
        fields = docs["selection"]["stage4"].get("measurement", {}) | _draw_inputs(draw)
        modes = {_teacher_mode(item, fields, plan) for item in arms.values()}
        require(len(modes) == 1, "Stage 4 arms resolve different teacher reference modes")
        if TEACHER_MODES[1] in modes:
            streamed = f"stage4[{teachers[0]}]"
        for n, item in arms.items():
            # An arm reads the prices and frontier of its own tier, and of its own case when the tier fans out.
            tier = item.get("tier", default)
            require(tier in stage3 and ("tier" not in item or None not in stage3), f"unknown Stage 4 tier for {n}")
            cases = stage3[tier]
            require("case" not in item or item["case"] in cases, f"unknown Stage 4 case for {n}")
            solve = tier_node("solve", tier, item.get("case") if item["kind"] == "pact" and len(cases) > 1 else None)
            stage4_arms[f"stage4[{campaign_label(n)}]"] = dict(
                kind=item["kind"], price=tier_node("price", tier), solve=solve, export=_stage4_arm(n, item, policy, solve))
        rows["stage4"] = dict.fromkeys(stage4_arms)

    def build(name):
        stage = stage_of(name)
        row = rows.get(stage, {}).get(name)
        location = candidates.get(name) or (row["placement"] if row else {})
        if (stage in EXPORT_ARMS and policy.get("export", {}).get("device") == "cuda"
                or stage == "wire-embedding" and draw[stage].get("measurement", {}).get("device", "cuda") == "cuda"):
            location = SPARK_PLACEMENT
        if stage == "select" and docs["selection"].get("select", {}).get("fill_control") is not None:
            location = SPARK_PLACEMENT
        extended = fleet is not BUILTIN_FLEET and stage in HOST_ROLE and name not in joins
        if extended and location == SPARK_PLACEMENT:
            location = dict(placement=location["placement"])  # Generation 1 wrote this list. The role decides here.
        req = _stage_resources(profile, name, location.get("placement"), location.get("allowed_hosts"),
                               nodes=1 if name == streamed else serving_nodes, duration=durations.get(name),
                               join=name in joins, capacities=capacities,
                               fleet=fleet, needs=host_needs(plan, _launch_options(docs, stage), stage) if extended else None)
        bind = dispatch.get(name)
        if extended and req.gpus:
            bind = _bind_eligibility(documents, bind, {h: fleet.host(h).platform for h in documents})
        return Node((*launcher, "--worker", stage), resource_req=req, bind_host=bind,
                    revision=revisions.get(name),
                    # Only the request, the parents and execution.revisions key a node. The commit is status metadata.
                    input_pins=dict(output_root=codec.sha256(str(out))))

    def prepare(name, parents):
        stage = stage_of(name)
        row = rows.get(stage, group_rows.get(stage, {})).get(name)
        if row and stage == "stage1":
            wires = _shard_pins(parents)
            inputs = row["inputs"]
            def bind_wire(shard):
                suffix = shard_suffix(shard)
                require(suffix in wires, f"missing wire suffix {suffix}")
                return shard | dict(wire_shard=wires[suffix])
            inputs = inputs | dict(shards=[bind_wire(s) for s in inputs["shards"]]) if "shards" in inputs else bind_wire(inputs)
            row = row | dict(inputs=inputs)
        return _prepare(docs, name, parents, row)

    def accept_planned(stage, request, output):
        refs = accept(stage, request, output)
        if stage == "plan" and plan_digest:
            require(refs["plan_inputs"]["sha256"] == plan_digest, "worker plan differs from preflight")
        return refs

    contract = dict(root=out / "objects", prepare=prepare, accept=accept_planned, store=CampaignStore)
    graph = CampaignGraph.pact(tuple(policy.get("arms", {})), policy.get("canary"), build, until=until,
                               routed=routed, rows=rows, row_parents=row_parents, stage4_arms=stage4_arms,
                               wire_embedding=embedding, mtp=mtp, stage3=stage3, default_tier=default,
                               capture_groups={s: tuple(names) for s, names in group_rows.items()}, **contract)
    if "package" in graph.nodes and "package" in docs:
        package = graph.nodes["package"]
        package = replace(package, after=(*package.after, "price", "solve", "stage1"))
        graph = CampaignGraph(graph.nodes | {"package": package}, **contract)
    unknown = revisions.keys() - graph.nodes.keys()
    require(not unknown, f"unknown execution.revisions nodes: {sorted(unknown)}")
    return graph


@dataclass(frozen=True, kw_only=True)
class FederatedPilot:
    """Trusted job bindings for one campaign. Keep the private controller settings out of job requests.

    experts maps the native wire or expert node to its signed manifest. The trusted workers supply
    the preparation, assembly or fallback, and release jobs through the same Node and pin interfaces.
    Prep publishes input_manifest and reference (w1, w3, w2, h13 and h2 tensors). Relay jobs
    also pin numeric_contract and either each Gram/prior by role or the RollingGramWindow tree. Supply leaf_ids and
    runtime to verify_queue. Mode A publishes seal and pool (DSV) or seal, catalog and selected (Qwen).
    DSV units carry candidate_receipts. The trusted manifest maps leaf|format to each receipt in mode_a.trusted_receipts.
    """
    family: DagModelFamily
    experts: dict
    nodes: dict
    prepare: Callable
    accept: Callable
    controller: dict = field(repr=False)
    verifier_public_key: bytes
    queue: TrustClass = TrustClass.PUBLIC_VOLUNTEER
    depth_pilots: tuple = ()
    staging_store: object = field(default=None, repr=False)
    relay_client: object = field(default=None, repr=False)
    boinc_submitter: object = field(default=None, repr=False)


def verify_collected_expert(verifier, collection, queue):
    """Call from a scheduled verification job. Return a verdict even for an invalid volunteer wire."""
    from .dag_federated_protocol import LeaseTransitionRecord
    from .dag_federated_verify_v2 import WireRejected, verify_expert_wire_v2

    manifest = verifier.manifest
    require(collection["manifest_sha256"] == manifest.sha256, "wrong collection manifest")
    if collection["state"] == FALLBACK:
        return dict(state=FALLBACK)
    require(collection["state"] == "CANDIDATE_COLLECTED"
            and collection["uploads"].keys() == manifest.expected_rate_bytes_map.keys(), "incomplete collection")

    def verify(item):
        label, pin = item
        record = _doc(pin)
        claim = WorkerClaimEnvelope.parse(record["claim"])
        lease = LeaseTransitionRecord.parse(record["lease"])
        require(lease.attempt_id == collection["attempt"] and claim.upload.rate_label == label, "wrong rate attempt")
        path = Path(pin["path"]).parent / claim.upload.wire_sha256
        raw = read_document(path, claim.upload.byte_size)[0]
        return verify_expert_wire_v2(verifier, claim, raw, lease=lease,
                                     worker_public_key=bytes.fromhex(record["worker_public_key"]))

    try:
        receipts = []
        items = iter(collection["uploads"].items())
        while batch := tuple(islice(items, queue.max_cpu_threads)):
            futures = [queue.submit(verify, item) for item in batch]
            receipts.extend(asdict(r) for f in futures for r in f.result())
    except WireRejected:
        return dict(state=Event.VERIFICATION_REJECTED, attempt=collection["attempt"])
    return dict(state="VERIFIED", attempt=collection["attempt"], receipts=receipts)


def _verify_job(spec):
    """Use the trusted preparation job's three weights and two Grams. Keep the signing seed local to the verifier."""
    from .artifact_store import regular_file
    from .dag_federated_protocol import SoftwareProvenanceRef, ed25519_public_key
    from .dag_federated_verify_v2 import ExpertVerifier, ScheduledVerifyQueue
    from .pact_campaign_io import read_tensors

    collection = _doc(spec["collection"])
    if collection["state"] == FALLBACK:
        return dict(state=FALLBACK)
    if "verified" in spec:
        return _doc(spec["verified"])
    with regular_file(dag_flux_backend.flux.verifier_seed_file()) as stream:
        seed = stream.read(33)
    require(ed25519_public_key(seed).hex() == spec["verifier_key"], "wrong verifier key")
    reference = read_tensors(Path("/"), spec["reference"])
    verifier = ExpertVerifier(manifest=WorkManifestV2.parse(spec["manifest"]),
        controller_public_key=bytes.fromhex(spec["controller_key"]), leaf_ids=spec["leaf_ids"],
        weights={k: reference[k] for k in EXPERT_ROLE_ORDER}, h13=reference["h13"], h2=reference["h2"],
        verifier_seed=seed, trusted_producer_runtime=SoftwareProvenanceRef.parse(spec["runtime"]),
        dsv41=spec["dsv41"], max_row_rel_frob=spec.get("max_row_rel_frob"))
    with ScheduledVerifyQueue(max_queue_depth=spec["cores"], max_queue_age_s=600, max_cpu_threads=spec["cores"]) as queue:
        return verify_collected_expert(verifier, collection, queue)


def _check_receipts(manifest, receipts, public, collection=None):
    expected = {(label, role) for label in manifest.expected_rate_bytes_map for role in EXPERT_ROLE_ORDER}
    uploads = collection["uploads"] if collection else {}
    claims = {label: WorkerClaimEnvelope.parse(_doc(pin)["claim"]) for label, pin in uploads.items()}
    seen = {}
    parsed = list(map(ServerVerifiedReceipt.parse, receipts))
    for r in parsed:
        require(r.authentic(public) and r.manifest_sha256 == manifest.sha256 and r.cell_id == manifest.cell_id
                and (r.rate_label, r.role) in expected and r.leaf_id == seen.setdefault(r.role, r.leaf_id),
                "invalid expert verification")
        if collection:
            claim = claims[r.rate_label]
            require(r.verification_mode == "CANDIDATE" and r.worker_claim_sha256 == claim.sha256
                    and (r.role, r.leaf_id) in {(e.role, e.leaf_id) for e in claim.upload.roles},
                    "receipt differs from the collected claim")
        else:
            require(r.verification_mode == "TRUSTED_FALLBACK_ENCODE", "expected trusted fallback receipts")
        expected.remove((r.rate_label, r.role))
    require(not expected and len(set(seen.values())) == 3, "missing expert verification")
    return parsed


def _accept_verdict(manifest, collection, verdict, public, controller):
    if collection["state"] == FALLBACK:
        require(verdict == dict(state=FALLBACK), "expected trusted fallback")
        return
    attempt = collection["attempt"]
    require(verdict["attempt"] == attempt and verdict["state"] in ("VERIFIED", Event.VERIFICATION_REJECTED),
            "wrong verification attempt")
    passed = verdict["state"] == "VERIFIED"
    if passed:
        _check_receipts(manifest, verdict["receipts"], public, collection)
    if controller:
        reason = controller.verified(manifest.sha256, attempt, passed)
        require(reason is None, reason)


def _accept_assembly(pins, request, public, dsv):
    """Check the exact signed roster, including each rejected rate, before the native join."""
    from .pact_campaign_wire import cache_wire_sha256, record_federated_wire

    fallback = request["route"] == FALLBACK
    docs = _doc(pins["receipts"]) if fallback else _doc(request["verdict"])["receipts"]
    manifest = WorkManifestV2.parse(request["manifest"])
    receipts = _check_receipts(manifest, docs, public, None if fallback else _doc(request["collection"]))
    if dsv:
        unit = _doc(pins["unit"])
        if fallback:
            require(unit.get("schema") == "dsv41.encode_unit.v1"
                    and not {"verified", "federated", "federated_candidate"} & unit.keys(),
                    "volunteer marker on trusted fallback")
            from .pqx_dsv41_federated_unit import unit_wire_digests

            observed = unit_wire_digests(Path(pins["unit"]["path"]).parent, unit)
            require(observed == {f"{r.leaf_id}|{r.rate_label}": r.wire_sha256 for r in receipts},
                    "fallback wire differs from signed receipt")
        else:
            require(unit.get("schema") == "dsv41.federated_unit.v2"
                    and not {"job", "host", "wall_s", "peak_bytes", "memory"} & unit.keys()
                    and unit["candidate_receipts"] == {f"{r.leaf_id}|{r.rate_label}": asdict(r) for r in receipts}
                    and unit["verified"] == {f"{r.leaf_id}|{r.rate_label}": r.sha256 for r in receipts},
                    "wrong federated unit receipts")
        return
    records = {}
    for pin in _shard_pins({"assembly": pins}).values():
        shard = _doc(pin)
        for fmt, group in shard["catalog"].items():
            for leaf, entry in group.items():
                require((leaf, fmt) not in records, "duplicate assembled wire")
                if fallback:
                    require(not {"federated", "verified", "federated_candidate"} & (entry.keys() | shard.keys()),
                            "volunteer marker on trusted fallback")
                records[leaf, fmt] = Path(pin["path"]).parent, entry
    require(records.keys() == {(r.leaf_id, r.rate_label) for r in receipts}, "wrong assembled wire roster")
    cells = {} if fallback else {(cell["leaf"], rate): CandidateCellRecord(**cell)
             for rate, pin in _doc(request["collection"])["uploads"].items() for cell in _doc(pin)["cells"]}
    catalog = {}
    for r in receipts:
        key = r.leaf_id, r.rate_label
        pool, entry = records[key]
        if fallback:
            require(cache_wire_sha256(pool, *key, entry) == r.wire_sha256, "fallback wire differs from signed receipt")
            continue
        record_federated_wire(catalog, cells[key], entry, r, verifier_key=public, manifest_sha256=manifest.sha256, pool=pool)
        require(catalog[r.rate_label][r.leaf_id] == entry, "wrong federated wire receipts")


def federated_pilot_graph(base, pilot, *, controller=None, staging_store=None, max_failures=3, max_row_rel_frob=None):
    """Splice collection into the native producer rows. A failed verification advances to the next DAG round."""
    from . import pact_campaign_wire
    from .dag_federated_backend import CAMPAIGNS, collection_node
    from .dag_federated_sidecars import prepared_inputs, public_metadata
    from .dag_federated_protocol import ed25519_public_key

    dsv = pilot.family == DagModelFamily.DSV41_UNIT_JSON
    store = controller.staging_store if controller else (staging_store or pilot.staging_store)
    maximum = store.config.max_single_upload_bytes if store is not None else MAX_SAFE_INTEGER
    family = pqx_dsv41_dag if dsv else pact_campaign_wire
    capture, depth, seal, score, solve = (("dsv41_capture", "dsv41_depth_gate", "dsv41_encode", "dsv41_b2", "dsv41_solve")
                                        if dsv else ("capture", "qwen_depth_gate", "wire", "stage1", "solve"))
    require(pilot.family in tuple(DagModelFamily) and pilot.experts and capture in base.nodes and score in base.nodes,
            "federation needs a complete pilot campaign")
    nodes, groups, work, replaced = dict(base.nodes), {}, {}, {}
    stages = list(FederatedDagStage)
    groups[capture], groups[seal], groups[score] = stages[0], stages[5], stages[6]

    def add(name, index, parents, manifest=None, node=None):
        require(name not in nodes, f"duplicate pilot stage {name}")
        groups[name], work[name] = stages[index], manifest
        nodes[name] = replace(node or pilot.nodes[stage_of(name)], after=tuple(dict.fromkeys(parents)))

    def depend(name, *parents):
        nodes[name] = replace(nodes[name], after=tuple(dict.fromkeys((*nodes[name].after, *parents))))

    if dsv:
        require(depth in nodes, "a pre-existing pool cannot replace the depth gate")
        groups[depth] = stages[1]
        depend(depth, capture)
    else:
        require(pilot.depth_pilots and all(n.startswith("wire[") and n in nodes for n in pilot.depth_pilots),
                "Qwen needs depth pilots")
        add(depth, 1, (capture, *pilot.depth_pilots))
        for name in base.nodes:
            if name.startswith("wire[") and name not in pilot.depth_pilots:
                depend(name, depth)
            if stage_of(name) == "stage1":
                depend(name, seal)
        depend(solve, score)
        groups[solve] = stages[6]

    manifests = set()
    for target, manifest in pilot.experts.items():
        if dsv and target in nodes:
            require(depth not in nodes[target].any_after, "sparse v6 units are assembly-only")
        require(target.startswith(seal + "[") and target in nodes and depth in nodes[target].after
                and manifest.sha256 not in manifests, "duplicate, pilot or unknown expert")
        if dsv:
            # Native encode descriptors have no parent inputs. A v6 depth gate is only a scheduling dependency.
            spec = base.prepare(target, {})
            if spec.get("op") == "encode":
                family.require_volunteer_unit(spec["plan_doc"], spec["unit"])
        manifests.add(manifest.sha256)
        suffix = manifest.sha256
        prep, prior = f"expert_prep[{suffix}]", None
        add(prep, 2, (depth, *nodes[target].after), manifest)
        for number in range(check.integer(max_failures, where="failure limit", minimum=1)):
            label = f"[{suffix}.{number}]"
            after = (prep, prior) if prior else (prep,)
            collect = "federated_collect" + label
            add(collect, 3, after, manifest, collection_node(manifest, after=after, queue=pilot.queue,
                filesystem=pilot.controller.get("object_root", CAMPAIGNS)))
            prior = "verify_queue" + label
            add(prior, 4, (*after, collect), manifest)
        fallback = f"trusted_fallback[{suffix}]"
        add(fallback, 4, (prep, collect, prior, *nodes[target].after), manifest)
        replaced[target] = fallback
        del nodes[target]
    for name, node in list(nodes.items()):
        if replaced.keys() & set(node.after):
            nodes[name] = replace(node, after=tuple(replaced.get(n, n) for n in node.after))
    if dsv:
        depend(score, seal)
        add(solve, 6, (score, seal))
        nodes[solve] = replace(nodes[solve], operation=PILOT_SOLVE)
    add("mode_a", 7, (seal, score, solve))
    if dsv:
        add("dsv41_export", 8, ("mode_a", solve))
        add("dsv41_served", 8, ("mode_a", "dsv41_export"))
        add("shipcard", 8, ("mode_a", "dsv41_served"))
    else:
        for name in base.nodes:
            if stage_of(name) in ("export-stage4", "stage4", "package", "verify"):
                depend(name, "mode_a")
                groups[name] = stages[8]
    validate_dag_stage_order(family.FEDERATED_DAG_FAMILY, {stage: {groups[parent] for name, s in groups.items() if s == stage
        for parent in nodes[name].after if parent in groups and groups[parent] != stage
        and not (stage_of(name) == "federated_collect" and stage_of(parent) == "verify_queue")}
        for stage in set(groups.values())})
    aliases = {new: old for old, new in replaced.items()}
    pool_role = "pool" if dsv else "catalog"

    def prepare(name, parents):
        stage = stage_of(name)
        manifest = work.get(name)
        if stage == "federated_collect":
            request = dict(queue=pilot.queue, manifest=asdict(manifest))
            if store is not None:
                pins = _one(parents, "expert_prep")
                _, keys, _ = public_metadata(manifest, pins, maximum)
                publication = {k: pins[k] for k in ("input_manifest", "numeric_contract", *keys) if k in pins}
                request.update(sidecar_keys=keys, publication=publication)
            return request
        if "mode_a" in parents:
            trusted = parents["mode_a"]
            seal_doc = TrustedPoolSealContract(**_doc(trusted["seal"]))
            release = trusted[pool_role]
            seal_doc.verify_release_input(str(Path(release["path"]).parent), release["sha256"])
            if not dsv:
                parents = {k: v | dict(catalog=release) if k in ("wire", "stage1") else v for k, v in parents.items()}
        if name in work:
            request = dict(pilot.prepare(name, parents))
            if manifest:
                request["manifest"] = asdict(manifest)
            if stage == "verify_queue":
                request.update(collection=_one(parents, "federated_collect")["collection"],
                    reference=_one(parents, "expert_prep")["reference"], dsv41=dsv, cores=nodes[name].resource_req.cores,
                    controller_key=ed25519_public_key(pilot.controller["keys"][pilot.queue]).hex(),
                    verifier_key=pilot.verifier_public_key.hex())
                if dsv:
                    if max_row_rel_frob is not None:
                        request["max_row_rel_frob"] = max_row_rel_frob
                    require(request.get("max_row_rel_frob") is not None, "DSV4.1 requires max_row_rel_frob")
                for parent, refs in parents.items():
                    if stage_of(parent) == "verify_queue" and _doc(refs["verdict"])["state"] == "VERIFIED":
                        request["verified"] = refs["verdict"]
            if stage == "trusted_fallback":
                verdict = _one(parents, "verify_queue")["verdict"]
                request.update(verdict=verdict, collection=_one(parents, "federated_collect")["collection"],
                               route=FALLBACK if _doc(verdict)["state"] != "VERIFIED" else "ASSEMBLE")
            if stage == "mode_a":
                request["candidate"] = parents[seal][pool_role]
            if "mode_a" in parents:
                request.update(mode_a=asdict(seal_doc), pool=seal_doc.trusted_pool_id)
                if stage == "dsv41_export":
                    request["verifier_public_key"] = pilot.verifier_public_key.hex()
                if stage == "shipcard":
                    request["build"] = request.get("build", {}) | dict(trusted_pool_manifest_sha256=seal_doc.trusted_manifest_sha256)
            return request
        request = base.prepare(name, {aliases.get(p, p): refs for p, refs in parents.items()
                                      if aliases.get(p, p) in base.parents[name]})
        if dsv and name == seal:
            request["fallback_receipts"] = {refs["unit"]["sha256"]: refs["receipts"] for p, refs in parents.items()
                                            if p in aliases and "receipts" in refs}
        return request

    def accept(stage, request, output):
        if stage == "federated_collect":
            ref = _file(output / "collection.json")
            doc = _doc(ref)
            require(doc["state"] in ("CANDIDATE_COLLECTED", FALLBACK)
                    and doc["manifest_sha256"] == WorkManifestV2.parse(request["manifest"]).sha256, "wrong collection")
            return dict(collection=ref)
        if stage not in extra:
            return base.accept(stage, request, output)
        if stage == "verify_queue":
            pins = dict(verdict=_file(output / "verdict.json"))
            _accept_verdict(WorkManifestV2.parse(request["manifest"]), _doc(request["collection"]),
                            _doc(pins["verdict"]), pilot.verifier_public_key, controller)
            return pins
        pins = pilot.accept(solve if stage == PILOT_SOLVE else stage, request, output)
        if stage == "expert_prep":
            validate = public_metadata if store is not None else prepared_inputs
            validate(WorkManifestV2.parse(request["manifest"]), pins, maximum)
        if stage == "trusted_fallback":
            _accept_assembly(pins, request, pilot.verifier_public_key, dsv)
            if request["route"] == FALLBACK and controller:
                manifest = WorkManifestV2.parse(request["manifest"])
                controller.commit(manifest.sha256, str(output), trusted_verification_passed=True, fallback=True)
        if stage == "mode_a":
            contract = TrustedPoolSealContract(**_doc(pins["seal"]))
            candidate, trusted = request["candidate"], pins[pool_role]
            require((str(Path(candidate["path"]).parent), candidate["sha256"]) ==
                    (contract.candidate_pool_id, contract.candidate_manifest_sha256), "different candidate pool")
            pool_id = str(Path(trusted["path"]).parent)
            contract.verify_release_input(pool_id, trusted["sha256"])
            if dsv:
                pqx_dsv41_dag.verify_mode_a_pool(_doc(trusted), contract, pilot.verifier_public_key,
                                                experts=pilot.experts.values())
            else:
                pact_campaign_wire.rebind_mode_a_catalog(_doc(candidate)["catalog"], _doc(trusted)["catalog"],
                    _doc(pins["selected"]), seal=contract, pool_id=pool_id, manifest_sha256=trusted["sha256"],
                    verifier_key=pilot.verifier_public_key)
        return pins

    extra = {nodes[name].operation or stage_of(name) for name in work}
    return CampaignGraph(nodes, root=base.root, prepare=prepare, accept=accept, store=base.store)


def coverage(spec):
    """Use the solver's own binding for every requested objective before submitting solve."""
    from .pact_campaign_io import campaign_case_inputs
    from .pact_v2_binder import CoverageError, _bind_case

    schedule = pin(Path("/"), spec["schedule"])
    failures = {}
    for name, case in spec["cases"].items():
        try:
            _bind_case(**campaign_case_inputs(spec, case, schedule=schedule))
        except CoverageError as exc:
            failures[name] = dict(objective=case["objective"], errors=str(exc).removeprefix("coverage_error: ").split(" | "))
    return failures


def _case_summaries(request):
    """Read each accepted case summary pin of a solve join. Return each case's result in the declared case order."""
    pins = request["case_summaries"]
    require(list(pins) == list(request["solve"]["cases"]), "join-solve needs one case summary per declared case")
    results = {}
    for name, ref in pins.items():
        cases = campaign_solve_json(pinned_bytes(Path("/"), ref), stage="solved")["cases"]
        require(list(cases) == [name], f"{name}: case summary belongs to another case")
        results[name] = cases[name]
    return results


def _check_runtime(plan, runtime):
    from .pact_campaign_ranks import campaign_rank_count

    ep = runtime.get("ep", runtime.get("ep_size", runtime.get("expert_parallel", 1)))
    degree = campaign_rank_count(plan, runtime, dict(tp_size=runtime["tp"], ep_size=ep))
    if ep > 1:
        require(plan.get("stacks"), "distributed EP requires a routed stack")
        require("ep" in runtime and "world_size" in runtime, "missing EP runtime dimensions")
    return degree


def _bind_rank_census(plan, census, export, binding, rank):
    from .pact_campaign_ranks import campaign_rank_count

    degree = _check_runtime(plan, census["runtime"])
    campaign_rank_count(plan, census, census["measurement"])
    check.integer(census["rank"], where="rank", minimum=rank, maximum=rank)
    ep_rank, tp_rank = divmod(rank, plan["tensor_parallel"])
    for name, expected in (("world_rank", rank), ("tp_rank", tp_rank), ("ep_rank", ep_rank)):
        if name in census or plan.get("expert_parallel", 1) > 1:
            check.integer(census.get(name), where=name, minimum=expected, maximum=expected)
    if degree > 1 or "stored_blobs" in binding or "export_binding_sha256" in census:
        require(census.get("export_binding_sha256") == export["sha256"], "census differs from export binding")


def _check_join(stage, request, output):
    from .commingling_receipt import load_commingling_penalties
    from .pact_campaign_jobs import execution_order

    arms = request["arms"]
    protocol = campaign_json((output / "protocol.json").read_bytes())
    require(protocol["arms"] == arms and all(row["purpose"] == stage for row in arms.values()),
            "wrong join purpose or roster")
    scope = campaign_json((output / "scope.json").read_bytes())
    ref = campaign_json((output / "receipt.pin.json").read_bytes())
    require(ref["path"] == "commingling_penalties.json", "invalid Stage 2 receipt")
    receipt = load_commingling_penalties(output / ref["path"], expected_sha256=ref["sha256"],
                                         expected_scope=scope, evidence_root=output)
    plan = _doc(request["plan_inputs"])
    degree = world_size(plan)
    if plan.get("expert_parallel", 1) > 1:
        from .pact_campaign_report import _verify_ep_receipt
        _verify_ep_receipt(plan, read_pin(output, ref), output)
    require(receipt.scope.profile_sha256 == request["plan_inputs"]["sha256"]
            and receipt.scope.tensor_parallel == degree
            and tuple(receipt.scope.rank_ownership) == tuple(f"rank{r}" for r in range(degree))
            and receipt.inventory_basis == "resident_tensors"
            and receipt.evidence["producer_catalog"].sha256 == request["catalog"]["sha256"]
            and receipt.scope.protocol_sha256 == _file(output / "protocol.json")["sha256"]
            == receipt.evidence["protocol"].sha256, "different Stage 2 scope or protocol")
    order = execution_order(request, Path("/"), {b["module"] for b in _doc(request["topology"])["blocks"]})
    phase = next(iter(receipt.scope.phases))
    # Read the immutable arm and rank documents ahead. Each one still refuses where the loop first uses it.
    pins = [ref for row in arms.values() for ref in (row["manifest"], row["export_binding"], *(
        r for pair in zip(row["census"], row["trials"]) for r in pair))]

    def document(ref):
        planned, take = next(reads)
        require(planned == ref, "arm documents were read out of order")
        return take()

    with closing(held_reads(pins, _doc)) as reads:
        for arm, row in arms.items():
            require(len(row["census"]) == len(row["trials"]) == degree, "incomplete rank roster")
            manifest = document(row["manifest"])
            require(receipt.evidence[f"manifest/{arm}"].sha256 == row["manifest"]["sha256"], "manifest differs")
            export = row["export_binding"]
            require(receipt.evidence[f"export/{arm}"].sha256 == export["sha256"], "export binding differs")
            binding = document(export)
            for rank in range(degree):
                for kind in ("census", "trials"):
                    suffix = f"/rank-{rank}" if degree > 1 else ""
                    require(receipt.evidence[f"{kind}/{arm}{suffix}"].sha256 == row[kind][rank]["sha256"],
                            f"different {kind} for {arm} rank {rank}")
                census, trials = (document(row[k][rank]) for k in ("census", "trials"))
                _bind_rank_census(plan, census, export, binding, rank)
                require(census["arm"] == arm and trials["rows"]
                        and trials["census_sha256"] == row["census"][rank]["sha256"]
                        and all(draw["order"] == order for draw in trials["rows"]), "wrong measured order or rank")
                stock = f"rank{rank}/stock" if rank else "stock"
                owners = [(k, m) for k, op in census["operators"].items() for m in op["modules"]]
                owners.extend((stock, m) for m in census["fixed_modules"])
                live = receipt.resident_bytes_by_rank(phase=phase, selected=owners)
                from .pact_checkpoint_files import reconcile_wire_bytes
                reconcile_wire_bytes(manifest, census)
                require(live[rank] == census["resident_cuda_bytes"],
                        f"wire or resident bytes differ for {arm} rank {rank}")
                if embedding := plan.get("embedding"):  # TP-sharded, one copy in each EP group
                    from .pact_embedding import served_reference_shards
                    modules = {embedding["runtime_module"], embedding["runtime_module"] + ".gather"}
                    selected = [(stock, m) for m in census["fixed_modules"] if m in modules]
                    # An MCW1 kind 1 reference holds the carries that its export manifest states, not the Stage 0 estimate.
                    require(receipt.resident_bytes_by_rank(phase=phase, selected=selected)[rank]
                            == served_reference_shards(embedding, manifest["modules"], degree)[rank],
                            "embedding resident bytes differ")
                if stage == "canary":
                    require(len(arms) == 1 and census["placement"]["layout"] == "uniform", "invalid bootstrap arm")
    refs = dict(receipt=_file(output / ref["path"]), scope=_file(output / "scope.json"))
    if stage == "canary":
        proof = _file(output / "execution_order.json")
        require(_doc(proof) == _order_proof(arms), "canary order differs from measured ranks")
        local_order = execution_order(request | dict(execution_order=proof), output, set(order))
        require(local_order == order, "canary evidence differs from measured order")
        refs["execution_order"] = proof
    return refs


def _order_proof(arms):
    """Downstream containers mount the join directory, including its evidence copies."""
    (arm, row), = arms.items()
    ranks = []
    for rank, (census, trials) in enumerate(zip(row["census"], row["trials"], strict=True)):
        suffix = f"/rank-{rank}" if len(row["census"]) > 1 else ""
        ranks.append({kind: dict(path=f"{kind}/{arm}{suffix}.data", sha256=ref["sha256"])
                      for kind, ref in (("census", census), ("trials", trials))})
    return dict(manifest_sha256=row["manifest"]["sha256"], ranks=ranks)


def _bound_package(request):
    template = request["template"]
    variant = campaign_label(template.get("variant", "blackwell"))
    variants = template.get("variants", {})
    edition = variants.get(variant, {})
    require("campaign" not in template and not edition.keys() & {"summary", "prices"},
            "package template overrides campaign pins")
    edition = dict(edition, prices=request["prices"], summary=request["report"])
    pins = _stage_pins(request, "plan_inputs", "topology", "catalog", "prices", "solved", "report", "selection")
    return dict(template, variant=variant, variants=variants | {variant: edition}, campaign=pins)


def _check_bound_pins(pins):
    prices, report = _doc(pins["prices"]), _doc(pins["report"])
    require(all(prices["inputs"][k] == pins[k] for k in ("plan_inputs", "topology", "catalog"))
            and _doc(pins["plan_inputs"])["topology_sha256"] == pins["topology"]["sha256"]
            and _doc(pins["catalog"])["plan_inputs"] == pins["plan_inputs"], "package belongs to another plan")
    require(report["prices_sha256"] == pins["prices"]["sha256"]
            and report["solved"]["sha256"] == pins["solved"]["sha256"], "different package report")
    require(_doc(pins["selection"])["selected"], "empty package selection")
    for key in ("topology", "solved"):
        pinned_bytes(Path("/"), pins[key])


def _check_package_inputs(request, output, *, publish=False):
    if "template" in request:
        bound = _bound_package(request)
        digest = codec.sha256(bound)
        if publish:
            _check_bound_pins(bound["campaign"])
            publish_atomic(output, codec.encoded(bound), name="package.json", sha256=digest)
        return dict(path=str(output / "package.json"), sha256=digest)
    package = _doc(request["package"])
    path = Path(request["package"]["path"])
    prices = read_pin(path.parent, package["variants"]["blackwell"]["prices"])
    require(all(prices["inputs"][k]["sha256"] == request[k]["sha256"] for k in ("plan_inputs", "topology")),
            "package belongs to another plan")
    require(any(v["summary"]["sha256"] == request["report"]["sha256"] for v in package["variants"].values()),
            "package does not include this report")
    return request["package"]


def _verify_package(root, package):
    from . import shipcard

    path = Path(package["path"])
    spec = _doc(package)
    require(not spec.get("exports"), "legacy exported frames cannot be verified")
    if path == root / "package.json":
        _check_bound_pins(spec["campaign"])
        root = root / "revisions"
        index = campaign_json((root / "catalog" / pact_checkpoint_catalog.INDEX).read_bytes())
        require(index.get("package_sha256") == package["sha256"], "catalog belongs to a different package")
    pact_checkpoint_catalog.verify_revision_trees(root, spec=path, shipcard=shipcard)
    _doc(package)
    return root


def accept(stage, request, output):
    """Return only checked, named stage outputs. The controller seals the whole tree separately."""
    def files(**names):
        return {role: _file(output / path) for role, path in names.items()}

    if stage == "plan":
        from .pact_campaign_report import _catalog_parallelism
        from .ngram_source import table_tensors

        refs = files(plan_inputs="plan_inputs.json", topology="topology.json")
        plan = _doc(refs["plan_inputs"])
        topology = _doc(refs["topology"])
        _catalog_parallelism(plan, topology)
        require(plan["topology_sha256"] == refs["topology"]["sha256"] and topology["blocks"]
                and world_size(request, plan) == world_size(plan) and plan["model"] == request["model"]
                and ("file_backed_tables" not in request or request["file_backed_tables"] == plan.get("file_backed_tables"))
                and plan["config_sha256"] == _file(Path(plan["model"]) / "config.json")["sha256"],
                "plan differs from request or topology")
        if patterns := plan.get("file_backed_tables"):
            tables = table_tensors(plan["fixed_source_bytes"], patterns)
            shared = plan["shared_files"]
            if shared or request.get("disk_offload"):
                require(tables.keys() == shared["weight_map"].keys()
                        and set(shared["weight_map"].values()) == shared["files"].keys()
                        and shared["payload_bytes"] == sum(tables.values()), "different file-backed table inventory")
        return refs
    if stage in ("canary", "stage2"):
        return _check_join(stage, request, output)
    if stage in ("uniform", "placements"):
        refs = files(placements="placements.json")
        arms = _doc(refs["placements"])
        require(arms.keys() == request["arms"].keys(), "incomplete placements")
        for name, arm in arms.items():
            require(arm["placement"]["layout"] == request["arms"][name]["layout"]
                    and arm["placement"].get("execution_order") == request.get("execution_order")
                    and arm["assignment"]["path"] == f"{name}.json" and read_pin(output, arm["assignment"]),
                    f"invalid placement for {name}")
        return refs
    if stage in (*EXPORT_ARMS, "measure"):
        arm, = request["arms"]
        plan = _doc(request["plan_inputs"])
        degree = world_size(plan, request["measurement"], request["arms"][arm])
        require(stage not in EXPORT_ARMS, "legacy export arms are retired")
        root = output / "work" / f"stage2-{arm}"
        refs = {}
        export = request["arms"][arm]["export_binding"]
        binding = _doc(export)
        for kind in ("census", "trials"):
            require({p.name for p in root.glob(f"{kind}-rank-*.json")} ==
                    {f"{kind}-rank-{r}.json" for r in range(degree)}, "wrong Stage 2 rank roster")
        for r in range(degree):
            for kind in ("census", "trials"):
                refs[f"{kind}/{r}"] = _file(root / f"{kind}-rank-{r}.json")
            census, trials = (_doc(refs[f"{kind}/{r}"]) for kind in ("census", "trials"))
            _bind_rank_census(plan, census, export, binding, r)
            require(census["arm"] == arm and trials["rows"]
                    and census["measurement"]["plan_inputs_sha256"] == request["plan_inputs"]["sha256"]
                    and trials["measurement"] == census["measurement"]
                    and census["placement"] == request["arms"][arm]["placement"]
                    and census["checkpoint_manifest_sha256"] == request["arms"][arm]["manifest_sha256"]
                    and trials["census_sha256"] == refs[f"census/{r}"]["sha256"], "wrong Stage 2 rank")
        if request["arms"][arm]["placement"]["layout"] == "uniform":
            refs["execution_order"] = _file(root / "execution_order.json")
        return refs
    if stage in CAPTURES and "sequence_group" in request["measurement"]:
        root = output / "work" / OPERATIONS.get(stage, stage)
        ref = _file(root / "sequence_group.json")
        record = _doc(ref)
        wanted = request["measurement"]["sequence_group"]
        owners = capture_owners(OPERATIONS.get(stage, stage), _doc(request["plan_inputs"]), _doc(request["topology"]))
        require(record["schema"] == CAPTURE_GROUP_SCHEMA and record["numeric_class"] and record["sequence_group"] == wanted
                and record["owners"].keys() == set(owners)
                and all(owner["rows"] == wanted["rows"] for owner in record["owners"].values()),
                "the worker captured another sequence group, owner roster or schema")
        for owner in record["owners"].values():  # The join reads and hashes the partials.
            path = verify_pin(root, {k: owner["partial"][k] for k in ("path", "size")})
            require(path.is_relative_to(root) and check.sha256(owner["partial"]["sha256"], where="partial"), "foreign group partial")
        return dict(group=ref)
    if stage in CAPTURES and "groups" in request:
        whole = {k: v for k, v in request.items() if k != "groups"}
        outputs = accept(stage, whole, output)
        records = capture_ready_records(OPERATIONS.get(stage, stage), request, Path("/"), outputs)
        ready = {f"ready/{owner}": _file(output / "ready" / f"{i:05d}.json") for i, owner in enumerate(records)}
        require(all(_doc(ready[f"ready/{owner}"]) == record for owner, record in records.items()),
                "capture readiness differs from its population")
        return outputs | ready
    if stage == "capture-routes":
        root = output / "work/capture-routes"
        ref = _file(root / "routes.json")
        return dict(route_capture=ref, routing_traces=_resolve_pins(_doc(ref)["routing_traces"], root))
    if stage in ("capture", "capture-mtp"):
        root = output / "work" / OPERATIONS[stage]
        ref = _resolve_pins(campaign_json((root / "hessian_capture.pin.json").read_bytes()), root)
        require(ref["path"] == str(root / "hessian_capture.references.json"), "wrong Hessian reference")
        from .calibration_capture_cache import open_hessian_reference
        with open_hessian_reference(Path(ref["path"])) as owner:
            identity = owner.canonical_manifest()["identity"]
            outputs = dict(hessian_reference=ref)
            digest = identity.get("hout_diag_sha256")
            require(bool(digest) == bool(request["measurement"].get("capture_hout_diag")),
                    "captured hout_diags differ from request")
            if digest:
                outputs["hout_diags"] = _file(root / "hout_diags.safetensors")
                require(outputs["hout_diags"]["sha256"] == digest, "different captured hout_diags")
            return {"mtp_" + k: v for k, v in outputs.items()} if stage == "capture-mtp" else outputs
    if stage in ("wire-mtp", "wire-embedding"):
        from .pact_campaign_io import embedding_catalog, read_wire_receipt
        root = output / "work" / stage
        name = "wire-shard" if stage == "wire-mtp" else stage
        ref = _resolve_pins(campaign_json((root / f"{name}.pin.json").read_bytes()), root)
        require(ref["path"] == str(root / f"{name}.json"), "wrong sidecar wire receipt")
        plan = _doc(request["plan_inputs"])
        spec = request["measurement"] | _stage_pins(request, "plan_inputs", "topology")
        spec["environment"] = _doc(request["environment"]) if "environment" in request else plan.get("environment")
        spec["image"] = request.get("image") or (spec["environment"] or {}).get("serving", {}).get("image")
        if stage == "wire-embedding":
            embedding_catalog(plan, spec | dict(embedding_wire=ref), Path("/"))
            return dict(embedding_wire=ref)
        _, shard = read_wire_receipt(plan, spec | dict(mtp_wires=ref), Path("/"), "mtp_wires", "MTP",
                                     "mtp_hessian_reference")
        require(shard["inputs"].get("mtp_hout_diags") == spec.get("mtp_hout_diags"), "different MTP output diagonals")
        mtp = plan["mtp_plan"]
        expected = {(fmt, u) for mod, fmt in mtp["formats"].items() for u in mtp["members"][mod]}
        require(expected and all(shard["catalog"].values())
                and expected == {(f, u) for f, group in shard["catalog"].items() for u in group},
                "different MTP wire roster")
        return dict(mtp_wires=ref)
    if stage in ("wire", "stage1") and "row" in request:
        row = request["row"]
        root = output / "work"
        inputs = row["inputs"]
        if "shards" in inputs:
            root /= "wire-bundles" if stage == "wire" else "b2-bundles"
        dest = root / row["name"]
        def local_pin(name):
            return campaign_json((dest / f"{name}.pin.json").read_bytes())
        if "shards" in inputs:
            refs = read_pin(dest, local_pin("bundle"))["shards"]
        else:
            refs = [local_pin("wire-shard" if stage == "wire" else "shard")]
        outputs = {}
        common = {k: v for k, v in inputs.items() if k != "shards"} | _stage_pins(request, "plan_inputs", "topology")
        for shard, ref in zip(inputs.get("shards", [inputs]), refs, strict=True):
            recorded = read_pin(dest, ref)["inputs"]
            require(all(recorded.get(k) == v for k, v in (common | shard).items()),
                    "shard differs from its plan")
            outputs[f"shard/{shard_suffix(shard)}"] = dict(ref, path=str(dest / ref["path"]))
        require(outputs and len(outputs) == len(refs), "missing or repeated shard")
        return outputs
    if stage == "wire" or _roster_join(stage, request):
        refs = files(roster="roster.json")
        require(_doc(refs["roster"]) == (request["shards"] if stage == "wire" else request), "different roster")
        if stage == "wire":
            refs.update(files(catalog="catalog.json"))
            require(refs["catalog"]["sha256"] == codec.sha256(wire_catalog_records(request, Path("/"))),
                    "wire catalog differs from receipts")
        return refs
    if stage == "stage1":
        refs = files(catalog="joined/catalog.json", sensitivity="joined/sensitivity.json")
        require(_doc(refs["catalog"])["plan_inputs"] == request["plan_inputs"], "different Stage 1 plan")
        require(_resolve_pins(_doc(refs["sensitivity"]), output / "joined"), "empty Stage 1 measurements")
        return refs
    if stage == "price":
        refs = files(prices="prices.json", schedule="schedule.json")
        priced = _doc(refs["prices"])
        require(priced["inputs"] == request and priced["schedule"]["path"] == "schedule.json"
                and priced["schedule"]["sha256"] == refs["schedule"]["sha256"], "different price inputs or schedule")
        return refs
    if stage in ("solve", "report"):
        refs = files(summary="stage3_frontier_summary.json")
        summary = campaign_solve_json(pinned_bytes(output, refs["summary"]), stage="solved")
        if stage == "solve":
            inputs = request["solve"] if _joined_solve(request) else request
            require(summary["schema"] == "prismaquant.pact_campaign.frontier.v1" and summary["inputs"] == inputs
                    and summary["cases"].keys() == inputs["cases"].keys(), "different solve request")
            # Each joined case is byte for byte the case of the summary its own solve row had accepted.
            require(not _joined_solve(request) or summary["cases"] == _case_summaries(request),
                    "joined solve differs from its accepted case summaries")
            for name, case in summary["cases"].items():
                _resolve_pins(case, output)
                frontier = read_pin(output, case["frontier"])
                require(frontier["complete"], "incomplete frontier")
                require({p["point_id"] for p in frontier["points"]} == case["points"].keys(), "wrong point roster")
        else:
            require(summary["schema"] == request["summary_schema"]
                    and summary["prices_sha256"] == request["prices"]["sha256"]
                    and summary["solved"]["sha256"] == request["solved"]["sha256"]
                    and summary["tracks"][request["track"]]["cases"], "invalid report")
        return refs
    if stage == "stage4":
        (name, arm), = request["arms"].items()
        root = output / "work" / f"stage4-{name}"
        ref = _file(root / "arm.json")
        doc = _doc(ref)
        require((doc["arm_name"], doc["kind"], doc["verdict"]) == (name, arm["kind"], "pass"),
                f"unverified served arm {name}")
        plan = _doc(request["plan_inputs"])
        mode = _teacher_mode(arm, request.get("measurement", {}), plan)
        require(doc.get("teacher_reference_mode", TEACHER_MODES[0]) == mode, f"{name} teacher reference mode differs")
        if arm["kind"] != "teacher":
            _check_runtime(plan, doc["runtime"])
            require(doc["teacher_logits"] == arm["teacher_logits"], "different teacher logits")
            return dict(arm=ref)
        # The DAG teacher runs before Stage 2. Each student binds its plan, model and runtime to that student's scope.
        logits = dict(doc["teacher_logits"], path=str(root / doc["teacher_logits"]["path"]))
        index = _doc(logits)
        require(doc.get("plan_inputs_sha256") == index.get("plan_inputs_sha256") == request["plan_inputs"]["sha256"]
                and doc["model_sha256"] == index["model_sha256"] and index.get("reference_mode", TEACHER_MODES[0]) == mode,
                f"{name} teacher differs from its plan or logits index")
        if mode == TEACHER_MODES[1]:  # A streamed teacher runs no vLLM engine, so it has no serving runtime.
            require(doc["runtime"].get("reference_mode") == mode, f"{name} streamed teacher runtime differs")
        else:
            _check_runtime(plan, doc["runtime"])
        return dict(arm=ref, teacher_logits=logits)
    if stage == "select":
        refs = files(selection="selection.json", validation="validation.json")
        selection = _doc(refs["selection"])
        require(selection["selected"] and _doc(refs["validation"])["results"], "no selection")
        _selected_tier(selection, request.get("arm_tiers"))
        return refs
    if stage == "package":
        package = _check_package_inputs(request, output)
        root = _verify_package(output, package)
        refs = dict(upload_plan=_file(root / pact_checkpoint_catalog.UPLOAD_PLAN))
        if "template" in request:
            refs["package"] = package
        return refs
    require(stage == "verify" and campaign_json((output / "verified.json").read_bytes()) == request,
            "invalid verification record")
    return files(verified="verified.json")


def _direct(run_stage, stage, spec, output):
    path = output.parent / f"{output.name}.json"
    write(path.parent, path.name, codec.encoded(spec))
    run_stage([stage, str(path), str(output)])


def _distributed_launch(plan, degree, options):
    ep = plan.get("expert_parallel", 1)
    require(degree == world_size(plan) and (ep == 1 or plan.get("stacks")), "wrong multi-device plan")
    config = distributed_options(options, ep, degree=degree)
    flux = dag_flux_backend.flux
    native = Path(os.environ["OUT"])
    allocation = native / "active-allocation.json"
    # The first native admission retains the allocation. The container verifies it again.
    if not allocation.exists():
        flux.verify_current_job(job_id=os.environ["FLUX_JOB_ID"], record_dir=native, source=flux._source_identity(Path.cwd().resolve()))
    active = decode_document(read_document(allocation, 16 << 20)[0])
    hosts = flux.allocation_hosts(active["execution"])
    rank = int(os.environ["FLUX_TASK_RANK"])
    local = int(os.environ["FLUX_TASK_LOCAL_ID"])
    require(len(hosts) == degree == int(os.environ["FLUX_JOB_NNODES"]) and 0 <= rank < degree
            and hosts[rank] == socket.gethostname().split(".")[0] and local == 0
            and os.environ.get("FLUX_JOB_SIZE", str(degree)) == str(degree), "wrong Flux serving allocation")
    record = native / hosts[rank]
    require(not record.is_symlink() and record.resolve() == record, "invalid container record directory")
    record.mkdir(exist_ok=True)
    return dict(master_addr=hosts[0], ep_size=ep, nodes=degree, hosts=hosts, rank=rank,
                world_size=degree, local_rank=local) | config, os.environ | {"PACT_CONTAINER_RECORD_DIR": str(record)}


def _measure(run_stage, stage, spec, output):
    """Materialize the existing checked job rows only inside an admitted worker."""
    from .pact_campaign_jobs import jobs

    work = output / "work"
    rows = output / "jobs"
    operation = OPERATIONS.get(stage, stage)
    request = dict(spec, stage=operation, work_dir=str(work))
    _check_worker_inputs(stage, request)
    selected = request.pop("row", None)
    stage2_arm = None
    if stage == "measure":
        stage2_arm, = request.pop("arms").items()
    if stage in ("wire", "stage1", "wire-mtp", "wire-embedding", *EXPORT_ARMS):
        request["measurement"] = dict(source_digest_cache=str(output.parent / "cache")) | spec["measurement"]
    nodes = int(os.environ.get("FLUX_JOB_NNODES", 1))
    distributed, run_options = None, {}
    degree = 1
    if stage in ("measure", "stage4"):
        plan = _doc(request["plan_inputs"])
        arm, = spec["arms"].values()
        if stage != "stage4" or not is_streamed_teacher(arm, spec["measurement"], plan):
            degree = world_size(plan, spec["measurement"], arm)
    require(degree == nodes, "wrong multi-device plan")
    if nodes > 1:
        distributed, run_options["env"] = _distributed_launch(plan, degree, request.pop("distributed", {}))
    require("distributed" not in request, "distributed launch requires multi-device serving")
    jobs(request, output, rows, rows, shard_row=selected, stage2_arm=stage2_arm, host_python=sys.executable,
         distributed=distributed)
    planned = campaign_json((rows / "jobs.json").read_bytes())
    require(len(planned) == 1, "worker requires exactly one job row")
    row, = planned
    require(row["hosts"] == degree == world_size(row) == nodes,
            "requires a multi-device plan with one worker per serving rank")
    if selected:
        require(row["name"] == selected["name"] and row["placement"] == selected["placement"]["placement"],
                "job differs from planned row")
    dest = Path(row["argv"][-1])
    require(dest.is_relative_to(work) and dest.name == row["name"], "wrong job destination")
    subprocess.run(row["argv"], check=True, **run_options)
    if stage in EXPORT_ARMS and "shared_proof" in request["measurement"]:
        arm, = request["arms"]
        root = work / f"export-arm-{arm}"
        _direct(run_stage, "arm-view", dict(plan_inputs=spec["plan_inputs"], shared_proof=request["measurement"]["shared_proof"],
                body=str(root / "checkpoint"), export_binding=_file(root / "export_binding.json")), output / "view")


def _execute(run_stage, stage, spec, output):
    if stage == "verify_queue":
        write(output, "verdict.json", codec.encoded(_verify_job(spec)))
    elif stage in CAPTURES and "groups" in spec:
        operation = OPERATIONS.get(stage, stage)
        capture_ready_records(operation, spec, Path("/"), {})  # Refuse an incomplete population before the merge.
        (output / "work").mkdir(parents=True)
        _direct(run_stage, f"join-{operation}", spec, output / "work" / operation)
        outputs = accept(stage, {k: v for k, v in spec.items() if k != "groups"}, output)
        for i, record in enumerate(capture_ready_records(operation, spec, Path("/"), outputs).values()):
            write(output, f"ready/{i:05d}.json", codec.encoded(record))
    elif stage == "wire" and "shards" in spec:
        join_wire_catalog(spec, Path("/"), output)
    elif _roster_join(stage, spec):
        write(output, "roster.json", codec.encoded(spec))
    elif stage == "solve" and _joined_solve(spec):
        # join-solve reads the full spec as a file pin and each case result in its declared order.
        _case_summaries(spec)
        full = write(output.parent, f"{output.name}-solve.json", codec.encoded(spec["solve"]))
        _direct(run_stage, "join-solve", dict(solve=dict(full, path=str(output.parent / full["path"])), case_results={
            c: str(Path(spec["case_summaries"][c]["path"]).parent) for c in spec["solve"]["cases"]}), output)
        accept(stage, spec, output)
    elif stage == "stage1" and "shards" in spec:
        _direct(run_stage, "join-stage1", spec, output / "joined")
    elif stage in GPU | EXPORT:
        _measure(run_stage, stage, spec, output)
    elif stage == "verify":
        root = Path(spec["revisions"]["path"])
        require(_campaign_tree(root, "package") == spec["revisions"]["sha256"], "revision tree changed")
        _verify_package(root, spec["package"])
        write(output, "verified.json", codec.encoded(spec))
    elif stage == "package":
        package = _check_package_inputs(spec, output, publish=True)
        run_stage(["package", package["path"], str(output / "revisions" if "template" in spec else output)])
    else:
        operation = {"uniform": "placements", "canary": "join-stage2", "stage2": "join-stage2"}.get(stage, stage)
        _direct(run_stage, operation, spec, output)
        if stage == "canary":
            write(output, "execution_order.json", codec.encoded(_order_proof(spec["arms"])))


def run_worker(run_stage, stage, request_path, digest, attempt):
    """Run a single authenticated request. The native job ID comes from Flux."""
    path = Path(request_path)
    directory = path.parent / attempt
    native = Path(os.environ["OUT"])
    try:
        require(native.parts[-2:] == directory.parts[-2:], "foreign attempt directory")
        request = _doc(dict(path=str(path), sha256=digest))
        require(request["schema"] == "prismaquant.pact_job.v1" and stage_of(request["name"]) == stage, "wrong request")
        rank = int(os.environ.get("FLUX_TASK_RANK", 0))
        nodes = int(os.environ.get("FLUX_JOB_NNODES", 1))
        if nodes > 1 or rank:
            require(stage in ("measure", "stage4") and 0 <= rank < nodes == int(os.environ["FLUX_JOB_SIZE"])
                    and os.environ["FLUX_TASK_LOCAL_ID"] == "0"
                    and world_size(_doc(request["spec"]["plan_inputs"])) == nodes, "wrong Flux rank layout")
        if rank:
            directory = directory.with_name(f"{attempt}-rank-{rank}")
        directory.mkdir()
        operation = request.get("operation", stage)
        require(operation == stage or (stage, operation) == ("dsv41_solve", PILOT_SOLVE), "wrong worker operation")
        output = directory / ("result" if operation in PRIVATE else "stage")
        evidence = {}
        telemetry = WorkerTelemetry(native if not rank else directory)
        with telemetry.hardware() if os.environ.get("CUDA_VISIBLE_DEVICES", "-1") not in ("", "-1") else nullcontext():
            if operation in pqx_dsv41_dag.STAGES:  # These workers time their own reads, encoding and writes.
                from .pqx_dsv41_workers import execute_dsv41
                evidence["memory"] = execute_dsv41(pqx_dsv41_dag.attempt_spec(request), output, telemetry, run_stage)
            elif operation in g3_dag.STAGES:
                run_stage(stage, request["spec"], output, telemetry)
            else:
                with telemetry.span("compute"):
                    _execute(run_stage, stage, request["spec"], output)
        if not rank:
            with telemetry.span("verify"):
                tree = _campaign_tree(output, operation, sync=True)
            publish_staged_json(directory / "completion.json", dict(key=path.parent.name, request=digest,
                                attempt=int(attempt), tree=tree, **evidence))
        return 0
    except (SystemExit, ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError, MemoryError,
            subprocess.CalledProcessError) as exc:
        cause = exc.__context__ if isinstance(exc, SystemExit) else exc
        code = exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 2
        if isinstance(exc, SystemExit) and exc.code == RESOURCE_EXIT:
            code = RESOURCE_EXIT
        if code in (137, 142, 143, 255) or code < 0:
            return 128 - code if code < 0 else code
        if isinstance(cause, HostYield):
            code, failure = 75, FailureClass.HOST_YIELD
        elif code == RESOURCE_EXIT or resource_refusal(cause):
            code, failure = RESOURCE_EXIT, FailureClass.RESOURCE_REFUSAL
        elif isinstance(cause, (TimeoutError, ConnectionError)) or code == 75:
            code, failure = 75, FailureClass.TRANSIENT_INFRA
        else:
            failure = FailureClass.CONTRACT_FAILURE
        print(f"{stage} {failure}: {cause}", file=sys.stderr)
        if os.environ.get("FLUX_TASK_RANK", "0") == "0":
            publish_staged_json(native / "failure.json", dag_flux_backend.failure_record(native, os.environ["FLUX_JOB_ID"], stage, code, failure))
        return code


def _observation(out):
    saved = campaign_json(read_document(Path(out).resolve() / "status.json", 16 << 20)[0])
    require(saved["schema"] == "prismaquant.pact_status.v1" and saved["target"] in ALL_TARGETS
            and saved["exit_code"] in (0, 2, 3, 4, 5), "unknown status")
    if saved["exit_code"] == 0:
        require(saved["target"] in saved["nodes"] and saved["nodes"].keys() == saved["attempts"].keys()
                and all(a["state"] == JobState.SUCCEEDED and a["pin"] for a in saved["attempts"].values()),
                "incomplete status")
    return saved


def campaign_status(out):
    """Check the published expansion against its terminal pin without querying the scheduler."""
    saved = _observation(out)
    attempt = saved["attempts"].get("dsv41_select")
    if "expanded_from" in saved and attempt and attempt["pin"]:
        receipt = _doc(attempt["pin"])
        require(receipt["node_key"] == attempt["key"] and saved["expanded_from"] == codec.sha256(
            receipt["outputs"] | {"@result": dict(sha256=attempt["key"])}), "invalid status expanded_from")
    return saved


def campaign_snapshot(plan, result, records):
    attempts = {}
    for name, record in result.records.items():
        root = records / record.node_key / str(record.attempt)
        attempts[name] = dict(**asdict(result.jobs[name]), key=record.node_key, attempt=record.attempt,
                              id=record.submission_id, pin=result.pins.get(name),
                              logs=[str(root / stream) for stream in ("stdout", "stderr")])
    missing = [n for n in plan["nodes"] if n not in result.accepted]
    first = next((n for n, v in result.jobs.items() if v.failure or v.state == JobState.DEPENDENCY_FAILED),
                 next(iter(missing), None))
    code, reason = 4, "UNRESOLVED"
    if result.coverage:
        code, reason, first = 5, "INSUFFICIENT_COVERAGE", "price"
    elif result.halted:
        code, reason = (3, "RESOURCE_REFUSAL") if result.replan_needed else (2, "CONTRACT_FAILURE")
        if code == 2 and result.jobs[first].failure == FailureClass.UNCLASSIFIED:
            reason = "UNCLASSIFIED"
    elif not missing:
        code, reason = 0, "VERIFIED"
    elif any(j.failure in RETRYABLE for j in result.jobs.values()):
        reason = "RETRIES_EXHAUSTED"
    elif any("byte ceiling" in w for w in result.waiting.values()) and not any(j.active for j in result.jobs.values()):
        code, reason = 3, "RESOURCE_REFUSAL"
    return plan | dict(observed_at=time.time(), attempts=attempts, missing=missing, first_unmet=first,
                       waiting=result.waiting, coverage=result.coverage, reason=reason, exit_code=code)


def _status_nodes(graph):
    return {n: dict(after=node.after, any_after=node.any_after, resources=asdict(node.resource_req)) for n, node in graph.nodes.items()}


def _preview_campaign(graph, plan, saved, gate):
    bound, accepted, missing = {}, {}, []
    for name, node in graph.walk(accepted, lambda g: plan.update(nodes=_status_nodes(g), expanded_from=g.expanded_from)):
        if all(p in accepted for p in node.after):
            job = bound[name] = graph.bind(name, bound, accepted)
            attempt = saved.get(name, {})
            if attempt.get("key") == job.spec.node_key and attempt.get("pin"):
                receipt = _doc(attempt["pin"])
                record = SubmissionRecord(attempt["key"], attempt["id"], tuple(receipt["previous"]))
                dispatch = job
                if node.bind_host is not None or node.resource_req.host_limit_bytes is not None:
                    path = Path(attempt["pin"]["path"])
                    intent = decode_document(read_document(path.parent / "intents" / path.name, 16 << 20)[0])
                    require(receipt["intent"] == codec.sha256(intent), "saved intent differs from terminal pin")
                    chosen = tuple(intent["chosen_hosts"])
                    saved_req = ResourceReq.from_dict(intent["spec"]["resource_req"])
                    dispatch = job.on_hosts(replace(node, resource_req=saved_req), record.attempt, chosen)
                    dispatch = replace(dispatch, final_cgroup_peak=receipt.get("final_cgroup_peak"))
                    spec = dispatch.attempt(record.attempt)
                    require(intent["spec"]["argv"][-3:] == list(spec.argv[-3:]), "saved host request differs")
                    _request_file(spec)
                outputs = dispatch.verify(node, record, graph.accept, install=False)
                require(receipt["state"] == JobState.SUCCEEDED and receipt["node_key"] == record.node_key
                        and receipt["submission_id"] == record.submission_id and receipt["attempt"] == record.attempt
                        and receipt["inputs"] == job.inputs and receipt["request"] == job.digest
                        and receipt["outputs"] == outputs, f"invalid saved result for {name}")
                accepted[name] = job.accepted(outputs)
                if failures := gate(name, accepted):
                    return plan | dict(exit_code=5, reason="INSUFFICIENT_COVERAGE", first_unmet=name, coverage=failures)
                continue
        missing.append(name)
        claims, capacity = storage_claims(node.resource_req)
        for fs, size in claims.items():
            if size > capacity[fs]:
                return plan | dict(exit_code=3, reason="RESOURCE_REFUSAL", first_unmet=name, device=fs,
                                   requested=size, available=capacity[fs])
    deferred = {n: [p for p in graph.parents[n] if p not in accepted] for n in missing if n not in bound}
    if graph.expansion and not graph.expanded_from:
        plan["expansion_pending"] = graph.expansion[0]
        missing.append(plan["target"])
        deferred[plan["target"]] = [graph.expansion[0]]
    return plan | dict(exit_code=0, reason="PREVIEW", missing=missing, first_unmet=next(iter(missing), None), deferred=deferred)


def _limits(profile, live):
    """Live host capacity packs GPUs, cores and memory per host. Only a backend without it needs slot ceilings.

    A recipe value is always checked, so ``max_concurrent: null`` is refused rather than read as no limit.
    """
    caps = {} if live else {p["placement"]: len(p["allowed_hosts"]) for p in WIRE_PLACEMENT.values()}
    # The fleet runs in parallel. A recipe can lower the width, but it cannot ask for the serial controller of old.
    concurrent = check.integer(profile["max_concurrent"], where="max_concurrent", minimum=2 if live else 1) if (
        "max_concurrent" in profile) else None if live else 8
    return dict(max_concurrent=concurrent,
                max_concurrent_per_placement=caps | placement_limits(profile.get("max_concurrent_per_placement", {})),
                max_retries=check.integer(profile.get("max_retries", 2), where="max_retries", minimum=0))


def _family(spec, until):
    """``(raw recipe, documents, graph builder, target, all targets)`` of a recipe. Each family runs on the one controller below."""
    doc = check.mapping(campaign_json(spec.read_bytes()), where="campaign recipe")
    schema = doc.get("schema")
    family = FAMILIES.get(schema)
    targets = family.TARGETS if family else TARGETS
    if family is pqx_dsv41_dag:
        targets = tuple(t for t in targets if (t == family.QM) == ("qm" in doc))
        if not until and not {"qm", "sparse_policy", "probe"} & doc.keys():
            until = "dsv41_b2"
    until = until or ("g3_measure" if family is g3_dag and not doc.get("comparisons") else targets[-1])
    require(until in targets, f"{until} is not a target of {schema}")
    raw, docs = (g3_dag.g3_recipe if family is g3_dag else family.recipe if family else _recipe)(spec, until)
    return raw, docs, partial(_graph, family=family) if family else _graph, until, targets


def _relay_settings(value):
    from .dag_federated_protocol import check_transport

    relay = dict(check.mapping(value, where="execution.federated.relay"))
    limits = {"window_s", "max_nonces", "handshake_timeout_s", "max_connections"}
    files = {"certfile", "keyfile", "operator_token_file"}
    require(relay.keys() <= limits | files | {"host", "port", "allow_insecure_tunnel", "operator_token_env"},
            "unknown federated relay setting")
    host = check.string(relay.pop("host", None), where="relay.host")
    port = check.integer(relay.pop("port", None), where="relay.port", minimum=0, maximum=65535)
    tunnel = relay.get("allow_insecure_tunnel", False)
    require(type(tunnel) is bool, "allow_insecure_tunnel must be a boolean")
    require(("certfile" in relay) == ("keyfile" in relay), "supply both certfile and keyfile")
    require(not {"operator_token_file", "operator_token_env"} <= relay.keys(), "supply one operator token source")
    for name in limits & relay.keys():
        check.integer(relay[name], where=name, minimum=1)
    for name in files & relay.keys():
        require(Path(check.absolute_posix_path(relay[name], where=name)).is_file(), f"missing relay {name}")
    check_transport(host, bool(relay.get("certfile")), tunnel)
    if "operator_token_file" in relay:
        token = Path(relay.pop("operator_token_file")).read_text().strip()
    elif "operator_token_env" in relay:
        name = check.string(relay.pop("operator_token_env"), where="operator_token_env", pattern=re.compile("[a-zA-Z_][a-zA-Z0-9_]*"))
        token = os.environ.get(name, "").strip()
    else:
        token = None
    if token is not None:
        relay["operator_token"] = check.string(token, where="operator token")
    return (host, port), relay


def _start_relay(stack, backend, address, **options):
    from threading import Event
    from .dag_federated_relay import make_server
    from .io_spans import PeriodicSampler

    server = make_server(address, backend, **options)
    stack.callback(server.server_close)
    server.daemon_threads = False  # Finish all requests before closing the database.
    started = Event()

    def serve():
        started.set()
        server.serve_forever(poll_interval=0.1)
        return False

    sampler = PeriodicSampler(serve, interval_s=1, name="federated-relay").start()
    started.wait()  # A stop before the first tick would leave shutdown waiting for serve_forever.
    stack.callback(sampler.join, timeout=5)
    stack.callback(server.shutdown)
    stack.callback(sampler.request_stop)


def _public_relay(pilot, settings):
    """Validate the queue, campaign and destinations before issuing staging tokens."""
    from .dag_federated_local_staging import LOCAL_MAX_OBJECT_BYTES
    from .dag_federated_protocol import ed25519_public_key
    from .dag_federated_r2_meter import R2SpendCeilingConfig
    from .federated_relay_client import RelayClient, StagingClient

    require(pilot is not None and pilot.experts
            and pilot.queue in (TrustClass.PUBLIC_VOLUNTEER, TrustClass.TRUSTED_REMOTE_FLEET),
            "v2 relay requires a public or trusted remote pilot")
    settings = dict(check.mapping(settings, where="relay_v2"))
    require(settings.keys() <= {"origin", "staging_origin", "staging_kind", "max_single_upload_bytes"},
            "unknown v2 relay setting")
    config = pilot.controller
    public = pilot.queue == TrustClass.PUBLIC_VOLUNTEER
    registry = config.get("campaign_registry")
    keys = config.get("keys", {})
    if public:
        require(registry is not None, "public queue needs a registry")
    else:
        require(pilot.boinc_submitter is None, "BOINC requires the public volunteer queue")
        require(config.get("workers") and not config.get("allow_public_enrollment")
                and TrustClass.PUBLIC_VOLUNTEER not in keys, "trusted remote fleet requires only static worker keys")
    require(not config.get("send") and len({m.binding.campaign_id for m in pilot.experts.values()}) == 1,
            "expected one approved campaign and one relay sender")
    seed = keys.get(pilot.queue)
    key = ed25519_public_key(seed)
    for manifest in pilot.experts.values():
        require(manifest.authentic(key), "wrong campaign signing key")
        if public:
            registry.authorize_work(manifest)
    client, store = pilot.relay_client, pilot.staging_store
    require((client is None) == ("origin" in settings) and (store is None) == ("staging_origin" in settings),
            "supply one relay and one staging store")
    if client is None:
        client = RelayClient(settings["origin"], seed, queue=pilot.queue)
    if store is None:
        kind = settings.get("staging_kind", "local")
        require(kind in ("local", "r2"), "unknown staging kind")
        maximum = LOCAL_MAX_OBJECT_BYTES if kind == "local" else R2SpendCeilingConfig.max_single_upload_bytes
        limits = R2SpendCeilingConfig(max_single_upload_bytes=settings.get("max_single_upload_bytes", maximum))
        store = StagingClient(settings["staging_origin"], key, config=limits)
    else:
        require(not {"max_single_upload_bytes", "staging_kind"} & settings.keys(), "use the configured store limit")
    require(client.queue == pilot.queue and key == client.mint.public_key == store.public_key
            and client.origin != getattr(store, "origin", None), "wrong relay or staging binding")
    return client, dict(config, staging_store=store, allow_public_enrollment=public, mint_upload_tokens=True)


def _fleet_backend(stack, local, profile, state_dir, *, dry_run=False, pilot=None):
    """Return the fleet backend and the validated staging store for graph construction."""
    if state_dir is None and "federated" not in profile and pilot is None:
        return local, None
    from .dag_federated_backend import CompositeFleetBackend, FederatedPullBackend, local_state_dir
    from .dag_federated_protocol import federated_number
    from .dag_federated_verify import AsymmetricVerifier

    options = dict(check.mapping(profile.get("federated", {}), where="execution.federated"))
    times = {"lease_s", "yield_pause_s", "affinity_hold_s"}
    require(options.keys() <= times | {"state_dir", "blob_root", "max_body_bytes", "max_unit_failures",
                                      "fail_pinned_on_yield", "relay", "relay_v2"}, "unknown execution.federated setting")
    for name in times & options.keys():
        federated_number(options[name], positive=name == "lease_s")
    require(type(options.get("fail_pinned_on_yield", False)) is bool, "fail_pinned_on_yield must be a boolean")
    check.integer(options.get("max_unit_failures", 3), where="max_unit_failures", minimum=1)
    cap = check.integer(options.setdefault("max_body_bytes", 16 << 20), where="max_body_bytes", minimum=1)
    client, config = None, pilot.controller if pilot else None
    if "relay_v2" in options or pilot and (pilot.relay_client is not None or pilot.staging_store is not None):
        require("relay" not in options, "select one relay version")
        client, config = _public_relay(pilot, options.pop("relay_v2", {}))
    elif config:
        require(not (config.get("allow_public_enrollment") or config.get("mint_upload_tokens")),
                "public enrollment and token minting require a validated v2 relay and staging store")
    relay = _relay_settings(options.pop("relay")) if "relay" in options else None
    blob_root = None
    if "blob_root" in options:
        blob_root = Path(check.absolute_posix_path(options.pop("blob_root"), where="blob_root"))
        require(blob_root.is_dir() and not blob_root.is_symlink(), "missing or invalid blob_root")
    if "state_dir" in options:
        configured = check.absolute_posix_path(options.pop("state_dir"), where="state_dir")
        if state_dir is None:
            state_dir = configured
    if state_dir is None:
        require(client is None, "v2 relay requires local controller state")
        return local, None
    root = local_state_dir(check.absolute_posix_path(str(state_dir), where="federated state directory"))
    blobs = blob_root or root / "blobs"
    if blob_root is None:
        require(not blobs.is_symlink() and (not blobs.exists() or blobs.is_dir()), "invalid default blob_root")
    if dry_run:
        return local, config["staging_store"] if client is not None else None
    if blob_root is None:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        blobs.mkdir(mode=0o700, exist_ok=True)
    fed = stack.enter_context(closing(FederatedPullBackend(
        root, verifier=AsymmetricVerifier(blob_root=blobs), blob_root=blobs,
        v2=config, **options)))
    if client is not None:
        from .federated_relay_client import RelayPump

        fed.relay_pump = RelayPump(fed.v2, client, pilot.experts.values(), boinc_submitter=pilot.boinc_submitter)
    if relay:
        address, settings = relay
        _start_relay(stack, fed, address, blob_root=blobs, max_body_bytes=cap, **settings)
    return CompositeFleetBackend(local, fed), fed.v2.staging_store if fed.v2 else None


def run_campaign(spec, out, *, until=None, dry_run=False, backend=None, ledger=LEDGER, records=RECORDS,
                 federated_state_dir=None, pilot=None, run_stage=None):
    with ExitStack() as stack:
        return _run_campaign(stack, spec, out, until, dry_run, backend, ledger, records, federated_state_dir, pilot, run_stage)


def _run_campaign(stack, spec, out, until, dry_run, backend, ledger, records, federated_state_dir, pilot=None, run_stage=None):
    spec, out = Path(spec).resolve(), Path(out).resolve()
    raw, docs, build, until, targets = _family(spec, until)
    if federated_state_dir is not None and "federated" not in docs["execution"]:
        docs = docs | dict(execution=docs["execution"] | dict(federated={}))
    profile = docs["execution"]
    checkout = Path(__file__).resolve().parents[1]
    native = not dry_run and backend is None
    if native:
        backend = dag_flux_backend.FluxBackend(checkout, records, fleet=_fleet(docs), ordered_map=ordered_map)
        source = backend._source["commit"]
    else:
        source = dag_flux_backend.flux._source_git(checkout, "rev-parse", "--verify", "HEAD^{commit}")
    admission = docs["gpu_admission"] if "gpu_admission" in docs else dag_flux_backend.GpuAdmission.from_execution(profile, spec.parent)
    if admission and not dry_run:
        require(isinstance(backend, dag_flux_backend.FluxBackend), "GPU preflight requires the Flux backend")
        if not native:
            from copy import copy
            backend = copy(backend)  # An injected backend can serve another recipe later.
        backend.admission = admission
    backend, staging_store = _fleet_backend(stack, backend, profile, federated_state_dir, dry_run=dry_run, pilot=pilot)
    capacities = getattr(backend, "host_capacity", dict)() or None
    limits = _limits(profile, capacities is not None)
    if "host_yield_threshold" in profile:
        limits["host_yield_threshold"] = check.integer(profile["host_yield_threshold"], where="host_yield_threshold", minimum=1)
    require(profile.get("commit", source) == source, "different source checkout")
    graph = (partial(build, run_stage=run_stage) if run_stage else build)(docs, out, until, capacities)
    if pilot:
        require(dry_run or getattr(getattr(backend, "federated", None), "v2", None), "missing v2 pull backend")
        graph = federated_pilot_graph(graph, pilot, staging_store=staging_store,
            controller=None if dry_run else backend.federated.v2,
            max_row_rel_frob=docs["pins"]["guard"]["max_row_rel_frob"] if pilot.family == DagModelFamily.DSV41_UNIT_JSON else None,
            max_failures=profile.get("federated", {}).get("max_unit_failures", 3))
    if native and any(node.resource_req.gpus for node in graph.nodes.values()):
        require(admission is not None, "live GPU campaigns require io_gate_path and admission_path in execution.json")
    nodes = _status_nodes(graph)
    plan = dict(schema="prismaquant.pact_status.v1", recipe=bytes_sha256hex(raw), target=until, source=source,
                targets=list(targets[:targets.index(until) + 1]), nodes=nodes, limits=limits)
    if "host_eligibility" in profile:
        plan["host_eligibility"] = profile["host_eligibility"]

    priced = {tier_node("price", tier): doc for tier, doc in _tiers(docs.get("cases", {})).items()}

    def gate(name, accepted):
        doc = priced.get(name)
        return coverage(_solve_spec(doc, accepted[name])) if doc else {}

    if "measurement" in docs and (world := world_size(docs["plan"])) > 1:
        name = f"measure[{docs['measurement']['canary']}]"
        if name in nodes and world > (available := graph.nodes[name].resource_req.nodes):
            return plan | dict(exit_code=3, reason="RESOURCE_REFUSAL", first_unmet=name,
                               requested_ranks=world, available_ranks=available)
    saved = _observation(out) if (dry_run or graph.expansion) and (out / "status.json").exists() else {}
    if graph.expansion and saved.get("recipe") == plan["recipe"] and saved["target"] == until and "expanded_from" in saved:
        if attempt := saved["attempts"].get(graph.expansion[0]):
            graph.published_expansion[attempt["key"]] = saved["expanded_from"]
    if dry_run:
        return _preview_campaign(graph, plan, saved.get("attempts", {}), gate)
    require_share(out)
    require_share(records)
    if hasattr(backend, "check_worker"):
        verified = {}
        if native:
            from .pqx_runtime import PIN

            plan_doc = docs.get("plan")
            if "plan" in docs:
                require(isinstance(plan_doc, dict) and plan_doc.get("lane", "pqx") == "pqx",
                        "native preflight requires a PQX plan")
            runtime = codec.sha256(dict(
                lane="pqx" if plan_doc is not None else None, pin=PIN,
                environment=plan_doc.get("environment") if plan_doc is not None else None,
                stages=sorted({stage_of(n) for n in graph.nodes}),
                draw=docs.get("draw"), measurement=docs.get("measurement"),
                runtime=docs.get("runtime"), execution=docs["execution"],
                pins=docs.get("pins"), recipe=plan["recipe"] if "plan" not in docs and "runtime" not in docs else None,
            ))
            verified = _worker_checks(checkout, source, runtime)
        _preflight(graph, docs, backend, verified)
    publish_atomic(out / "revisions", raw, name=plan["recipe"])

    with closing(ControllerLedger(ledger)) as db, ExitStack() as services:
        controller = Reconciler(graph, backend, db, records / "pins", gate=gate, out=out, **limits)
        pump = getattr(getattr(backend, "federated", None), "relay_pump", None)
        if pump:
            pump.start(services)
        previous, seen = set(), None
        try:
            while True:
                if pump and pump.failure:
                    raise pump.failure
                result = controller.reconcile()
                if len(graph.nodes) != len(plan["nodes"]):
                    plan.update(nodes=_status_nodes(graph), expanded_from=graph.expanded_from)
                snapshot = campaign_snapshot(plan, result, records)
                atomic_write_bytes(out / "status.json", codec.encoded(snapshot))
                if snapshot["exit_code"] != 4:
                    return snapshot
                unknown = {n for n, j in result.jobs.items() if j.state == JobState.UNKNOWN}
                if not any(j.state in (JobState.PENDING, JobState.RUNNING) for j in result.jobs.values()):
                    if not result.waiting_for_lease and result.retry_after_s is None and unknown <= previous:
                        return snapshot
                previous = unknown
                seen = _await_change(backend, result.watched, seen, result.retry_after_s)
        finally:
            controller.telemetry.summarize()


def _await_change(backend, watched, seen=None, retry_after_s=None):
    """Sleep until a watched job ends or the fallback expires. Reconciliation alone decides what happened.

    Return the watched jobs after a wake. If the next call has the same jobs (``seen``), that wake changed nothing: pause
    after the next one, so that false wakes cannot become a busy loop.
    """
    timeout = min(RECONCILE_FALLBACK_S, retry_after_s or RECONCILE_FALLBACK_S)
    woken = watched and hasattr(backend, "wait") and backend.wait(watched, timeout)
    if not watched and retry_after_s:
        time.sleep(retry_after_s)
    elif not woken or watched == seen:
        time.sleep(1)  # Also the pace after a watcher fault, a fallback, or with nothing to watch.
    return watched if woken else None


def resolve_campaign(out, node, *, backend=None, ledger=LEDGER, records=RECORDS, federated_state_dir=None):
    out = Path(out).resolve()
    if backend is None:
        backend = dag_flux_backend.FluxBackend(Path(__file__).resolve().parents[1], records, ordered_map=ordered_map)
    with ExitStack() as stack, closing(ControllerLedger(ledger)) as db:
        backend, _ = _fleet_backend(stack, backend, {}, federated_state_dir)
        saved = campaign_status(out)
        attempt = saved["attempts"][node]
        job = Reconciler(None, backend, db, records / "pins", out=out).abandon(node, attempt, out / "objects")
        attempt.update(asdict(job))
        saved.update(reason="ABANDONED", first_unmet=node, exit_code=2, observed_at=time.time())
        atomic_write_bytes(out / "status.json", codec.encoded(saved))
    return dict(exit_code=0, reason="ABANDONED", node=node, key=attempt["key"], attempt=attempt["attempt"])


def main(argv, run_stage=None):
    if argv[:2] == ["run", "--check-worker"] and argv[2:] in ([], ["host"], ["container"]):
        from . import pact_campaign_jobs  # noqa: F401
        if argv[2:] != ["container"]:
            import torch  # noqa: F401
            import safetensors.torch  # noqa: F401
            import scipy.optimize  # noqa: F401
        if argv[2:]:
            print(socket.gethostname().split(".")[0], sys.executable)
        else:
            print(sys.executable)
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("run", help="Start or resume a pinned campaign")
    start.add_argument("spec", type=Path)
    start.add_argument("out", type=Path)
    start.add_argument("--until", choices=ALL_TARGETS, help="Default: the last target of the recipe")
    start.add_argument("--dry-run", action="store_true")
    commands.add_parser("status", help="Read the last saved observation").add_argument("out", type=Path)
    resolve = commands.add_parser("resolve", help="Confirm that an unknown job and all its processes have stopped")
    resolve.add_argument("out", type=Path)
    resolve.add_argument("node")
    for command in (start, resolve):
        command.add_argument("--federated-state-dir", type=Path, help="Local state directory for pull workers")
    resolve.add_argument("--abandon", action="store_true", required=True, help="Release the lease and byte claim")
    args = vars(parser.parse_args(argv))
    args.pop("abandon", None)
    try:
        result = {"run": partial(run_campaign, run_stage=run_stage), "resolve": resolve_campaign, "status": campaign_status}[args.pop("action")](**args)
    except (KeyError, TypeError, ValueError, OSError, AttributeError, IndexError) as exc:
        result = dict(exit_code=2, reason="CONTRACT_FAILURE", detail=str(exc))
    except (RuntimeError, sqlite3.Error, subprocess.SubprocessError) as exc:
        result = dict(exit_code=4, reason="UNRESOLVED", detail=str(exc))
    print(codec.text(result))
    return result["exit_code"]
