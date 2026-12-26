"""Offline G3 validation nodes for the fleet campaign controller."""
from pathlib import Path
import re

from .dag_flux_backend import fleet_capacity
from .dag_graph import CampaignGraph, Node, stage_of
from .dag_protocol import ResourceReq, check, eligible_hosts_for
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_campaign_io import campaign_json, campaign_label, read_pin, require

SCHEMA = "prismaquant.g3_campaign.v1"
TARGETS = ("g3_preflight", "g3_measure", "g3_compare")
STAGES = frozenset((*TARGETS, "g3_shard"))
MANIFEST = "G3_MANIFEST.json"
RESULT = "result.json"


def _g3_pin(base, ref):
    require(check.mapping(ref, where="G3 pin").keys() == {"path", "sha256"}, "expected a G3 file pin")
    return dict(path=str((base / check.string(ref["path"], where="path")).resolve(strict=True)),
                sha256=check.sha256(ref["sha256"], where="G3 pin"))


def _g3_read(ref):
    return read_pin(Path("/"), ref)


def g3_recipe(path, until):
    raw = Path(path).read_bytes()
    doc, base = campaign_json(raw), Path(path).parent
    require(until in TARGETS and doc.get("schema") == SCHEMA, "unknown G3 schema or target")
    require(doc.get("mode", "g3_v2") == "g3_v2", "unknown G3 mode")
    allowed = {"schema", "mode", "arms", "execution", "comparisons"}
    require(doc.keys() <= allowed, "unknown G3 recipe section")
    profile = check.mapping(doc.get("execution", {}), where="execution")
    if "path" in profile:
        profile = _g3_read(_g3_pin(base, profile))
    require(profile.keys() <= {"python", "commit", "resources", "cpu_resources", "eligible_hosts", "host_eligibility",
                               "max_concurrent", "max_concurrent_per_placement", "max_retries",
                               "revisions", "federated"}, "unknown G3 execution setting")
    if "host_eligibility" in profile:
        refs = profile["host_eligibility"]
        profile["host_eligibility"] = [_g3_pin(base, r) for r in (refs if isinstance(refs, list) else [refs])]
    tasks = {}
    for name, item in check.mapping(doc.get("arms"), where="arms").items():
        campaign_label(name)
        fields = dict(check.mapping(item, where=name))
        count = check.integer(fields.pop("shards", 1), where="shards", minimum=1)
        resources = check.mapping(fields.pop("resources", {}), where=f"{name}.resources")
        ref = _g3_pin(base, fields)
        config = _g3_read(ref)
        require(config.get("schema") == "prismaquant.g3_v2/1" and
                re.fullmatch(r"(cpu|cuda)(:[0-9]+)?", config.get("device", "")), "expected a G3 v2 config and device")
        tasks[name] = dict(config=ref, shards=count, device=config["device"], resources=resources)
    require(tasks, "empty G3 arms")
    comparisons = check.mapping(doc.get("comparisons", {}), where="comparisons")
    for label, pair in comparisons.items():
        campaign_label(label)
        require(check.mapping(pair, where=label).keys() == {"pick", "baseline"} and
                pair["pick"] != pair["baseline"] and set(pair.values()) <= tasks.keys(), "invalid G3 comparison")
    require(until != "g3_compare" or comparisons, "g3_compare needs comparisons")
    return raw, dict(execution=profile, tasks=tasks, comparisons=comparisons)


def g3_graph(docs, out, until, capacities, *, fleet, documents, launcher, store):
    profile = docs["execution"]
    inventory = capacities or fleet_capacity(fleet)
    revisions = profile.get("revisions", {})
    cpu = ResourceReq.from_dict(dict(cores=4, memory_gib=8, placement="x86_64") | profile.get("cpu_resources", {}))
    require(not cpu.gpus and cpu.nodes == 1, "G3 metadata requires one CPU host")
    nodes, specs = {}, {}

    def bind(request, chosen):
        host, = chosen
        if host in documents:
            request["spec"].update(qualified_host=host, host_eligibility=documents[host])
        return request

    def add(name, after=(), req=cpu, **spec):
        stage = stage_of(name)
        nodes[name] = Node((*launcher, "--worker", stage), tuple(after), req,
                           input_pins=dict(output_root=codec.sha256(str(out))), revision=revisions.get(name),
                           bind_host=bind if documents else None)
        specs[name] = spec

    def resources(task):
        fields = check.mapping(profile.get("resources", {}), where="execution.resources") | task["resources"]
        missing = {"cores", "memory_gib", "walltime_s"} - fields.keys()
        require(not missing, f"G3 measurement requires explicit resources: {', '.join(sorted(missing))}")
        gpu = int(task["device"].startswith("cuda"))
        require(fields.setdefault("gpus", gpu) == gpu, "G3 resources disagree with the device")
        fields.setdefault("placement", "gpu" if gpu else "x86_64")
        if "eligible_hosts" in profile:
            require("eligible_hosts" not in fields, "duplicate eligible_hosts")
            fields["eligible_hosts"] = profile["eligible_hosts"]
        if gpu:
            admitted = fleet.names("probe")
            require(admitted and set(fields.setdefault("eligible_hosts", admitted)) <= set(admitted)
                    and fields["eligible_hosts"], "unqualified G3 GPU host")
        req = ResourceReq.from_dict(fields)
        require(req.nodes == 1, "each G3 job runs on one host")
        eligible_hosts_for(req, inventory)
        return req

    names = docs["tasks"]
    for name, task in names.items():
        before = f"g3_preflight[{name}]"
        add(before, task=task)
        if until == "g3_preflight":
            continue
        req = resources(task)
        parents = [before]
        if task["shards"] > 1:
            parents = []
            for i in range(task["shards"]):
                shard = f"g3_shard[{name}.{i}]"
                add(shard, (before,), req, task=task, index=i)
                parents.append(shard)
        add(f"g3_measure[{name}]", parents, req, task=task)

    add("g3_preflight", (f"g3_preflight[{n}]" for n in names), labels=list(names))
    if until != "g3_preflight":
        add("g3_measure", ("g3_preflight", *(f"g3_measure[{n}]" for n in names)), labels=list(names))
    if until == "g3_compare":
        for name, pair in docs["comparisons"].items():
            add(f"g3_compare[{name}]", ("g3_measure",), pair=pair)
        add("g3_compare", (f"g3_compare[{n}]" for n in docs["comparisons"]), labels=list(docs["comparisons"]))

    def prepare(name, parents):
        spec = specs[name]
        refs = [v["result"] for k, v in parents.items() if k != "g3_preflight"]
        return dict(spec, inputs=refs)

    require(until in nodes and not revisions.keys() - nodes.keys(), "unknown G3 target or revision")
    return CampaignGraph(nodes, root=Path(out) / "objects", prepare=prepare, accept=accept_g3, store=store)


def accept_g3(stage, spec, output):
    path = output / (MANIFEST if "labels" in spec else RESULT)
    result = campaign_json(path.read_bytes())
    refs = dict(result=dict(path=str(path), sha256=file_sha256hex(path)))
    if "labels" in spec:
        require(result == dict(schema="prismaquant.g3_manifest.v1", stage=stage,
                               results=dict(zip(spec["labels"], spec["inputs"], strict=True))), "wrong G3 manifest")
    elif stage == "g3_measure" and "task" in spec:
        require(result["configuration"]["sha256"] == spec["task"]["config"]["sha256"]
                and result["measurement"]["status"] == "succeeded" and len(result["artifacts"]) == 2,
                "invalid G3 result")
        refs["kl"], refs["agreement"] = result["artifacts"]
    return refs
