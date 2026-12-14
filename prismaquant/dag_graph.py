"""Bind a job only after its inputs have passed acceptance."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from graphlib import TopologicalSorter
from pathlib import Path
import re

from .dag_protocol import JobSpec, ResourceReq, check, compute_node_key
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .staged_manifest import publish_staged_json, read_document

TARGETS = ("plan", "capture", "wire", "stage1", "canary", "stage2", "price", "solve",
           "report", "stage4", "select", "package", "verify")


@dataclass(frozen=True)
class Node:
    argv: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    resource_req: ResourceReq = ResourceReq()
    input_pins: Mapping[str, str] = field(default_factory=dict)
    receipt: str | None = None
    revision: str | int | None = None
    bind_host: Callable[[dict, tuple[str, ...]], dict] | None = None


def stage_of(name):
    return name.partition("[")[0]


def _pact_edges(arms, canary, routed):
    edges = {"plan": ()}
    if routed:
        edges["capture-routes"] = ("plan",)
    edges["capture"] = tuple(edges)
    edges["wire"] = tuple(edges)
    edges["stage1"] = tuple(edges)
    common = tuple(edges)
    if canary is not None:
        check.require(canary in arms and len(set(arms)) == len(arms), "invalid canary or arm roster")
        for arm in (canary, *(a for a in arms if a != canary)):
            check.string(arm, where="arm", pattern=re.compile(r"[\w.-]+"))
            bootstrap = arm == canary
            placement = "uniform" if bootstrap else "placements"
            if bootstrap:
                edges[placement] = ("plan",)
            export = f"export-arm[{arm}]"
            edges[export] = (*common, placement)
            edges[f"measure[{arm}]"] = (*common, placement, export)
            if bootstrap:
                edges["canary"] = (*common, export, f"measure[{arm}]")
                edges["placements"] = ("plan", "canary")
        edges["stage2"] = (*common, "canary", "placements",
                           *(f"{stage}[{arm}]" for arm in arms for stage in ("export-arm", "measure")))
    edges.update(price=("plan", "stage1", "stage2"), solve=("price", "stage2"),
                 report=("price", "solve"), stage4=(*common, "stage2", "price", "solve", "report"),
                 select=("stage2", "price", "solve", "stage4"), package=("plan", "report", "select"),
                 verify=("package",))
    return edges


@dataclass(frozen=True)
class BoundJob:
    spec: JobSpec
    digest: str
    inputs: dict
    request: dict | None
    root: Path | None
    store: object
    request_name: str = "request.json"

    def accepted(self, outputs):
        # Preserve provenance even when two requests produce the same bytes.
        return outputs | {"@result": dict(sha256=self.spec.node_key)}

    def on_hosts(self, node, number, chosen):
        if node.bind_host is None:
            return self
        check.require(self.request is not None and len(chosen) == node.resource_req.nodes,
                      "host binding requires a request and selected hosts")
        request = node.bind_host(deepcopy(self.request), chosen)
        check.require(isinstance(request, dict) and request.get("name") == self.request["name"],
                      "host binding changed the node name")
        digest = bytes_sha256hex(codec.encoded(request) + b"\n")
        return replace(self, request=request, digest=digest, request_name=f"request-{number}.json")

    def publish_request(self):
        if self.root is None:
            return
        if self.request_name == "request.json":
            self.store.publish_request(self.root, self.request, self.digest)
        else:
            path = self.root / self.request_name
            self.root.mkdir(parents=True, exist_ok=True)
            check.require(publish_staged_json(path, self.request) == self.digest, "attempt request digest differs")
            path.chmod(0o444)

    def attempt(self, number, *, write=False):
        spec = replace(self.spec, attempt=number)
        if self.root is None:
            return spec
        if write:
            self.publish_request()
        return replace(spec, argv=(*spec.argv, str(self.root / self.request_name), self.digest, str(number)))

    def verify(self, node, record, accept, *, install):
        if self.root is None:
            if node.receipt is None:
                return {}
            return {"receipt": dict(path=node.receipt, sha256=bytes_sha256hex(read_document(node.receipt, 16 << 20)[0]))}
        return self.store.verify(self, record, accept, install=install)


class CampaignGraph:
    @classmethod
    def pact(cls, arms, canary, build, *, until="verify", routed=False, rows=None, teacher=None, **kwargs):
        check.require(until in TARGETS, "unknown target")
        edges = _pact_edges(arms, canary, routed)
        required = {until}
        for name in reversed(edges):
            if name in required:
                required.update(edges[name])
        check.require(required <= edges.keys(), "missing canary")
        edges = {n: edges[n] for n in edges if n in required}
        for stage, names in (rows or {}).items():
            parents = edges[stage]
            for name in names:
                edges[name] = (*parents, teacher) if stage == "stage4" and name != teacher else parents
            edges[stage] = ("plan", *names)
        return cls({n: replace(build(n), after=parents) for n, parents in edges.items()}, **kwargs)

    def __init__(self, nodes, *, root=None, prepare=None, accept=None, store=None):
        check.require(bool(nodes), "empty campaign")
        check.require((root is None) == (prepare is None) == (accept is None) == (store is None), "incomplete stage contract")
        self.root, self.prepare, self.accept, self.store = root, prepare, accept, store
        self.parents = {name: tuple(node.after) for name, node in nodes.items()}
        for name, parents in self.parents.items():
            check.string(name, where="node", pattern=re.compile(r"[\w.-]+(?:\[[\w.-]+\])?"))
            check.require(len(set(parents)) == len(parents) and set(parents) <= nodes.keys(),
                          f"{name} has duplicate or missing dependencies")
        self.nodes = {n: nodes[n] for n in TopologicalSorter(self.parents).static_order()}

    def bind(self, name, bound, accepted):
        node = self.nodes[name]
        pins = dict(node.input_pins)
        parents = {p: accepted[p] for p in node.after}
        for parent, refs in parents.items():
            for role, ref in refs.items():
                label = f"{parent}/{role}"
                check.require(label not in pins, "duplicate input pin")
                pins[label] = ref["sha256"]
        stage = stage_of(name)
        after = tuple(bound[p].spec.node_key for p in parents)
        request = None
        if self.prepare:
            request = dict(schema="prismaquant.pact_job.v1", name=name, spec=self.prepare(name, parents))
            if node.revision is not None:
                check.require(type(node.revision) in (str, int) and str(node.revision).strip(), "invalid revision")
                request["revision"] = node.revision
            digest = codec.sha256(request)
        else:
            digest = codec.sha256(dict(name=name, argv=node.argv, receipt=node.receipt))
        key = compute_node_key(stage, digest, pins)
        spec = JobSpec(key, node.argv, node.resource_req, after, operation=stage if request else None)
        return BoundJob(spec, digest, pins, request, self.root / key if request else None, self.store)
