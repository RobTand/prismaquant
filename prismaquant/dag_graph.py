"""Bind a job only after its inputs have passed acceptance."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from graphlib import TopologicalSorter
from pathlib import Path
import re

from .artifact_store import ArtifactStore, SourceFence, publish_atomic, tree_digest
from .dag_protocol import JobSpec, ResourceReq, check, compute_node_key
from .digests import DIRECT_ASCII_STRICT as codec
from .staged_manifest import decode_document, read_document

TARGETS = ("plan", "capture", "wire", "stage1", "canary", "stage2", "price", "solve",
           "report", "stage4", "select", "package", "verify")
# References in these trees contain absolute paths. Install them under private version paths.
PRIVATE = {"capture-routes", "capture", "wire", "stage1"}


@dataclass(frozen=True)
class Node:
    argv: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    resource_req: ResourceReq = ResourceReq()
    input_pins: Mapping[str, str] = field(default_factory=dict)
    receipt: str | None = None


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
                 select=("stage2", "price", "solve", "stage4"), package=("report", "select"),
                 verify=("package",))
    return edges


@dataclass(frozen=True)
class BoundJob:
    spec: JobSpec
    digest: str
    inputs: dict
    request: dict | None
    root: Path | None

    def attempt(self, number, *, write=False):
        spec = replace(self.spec, attempt=number)
        if self.root is None:
            return spec
        if write:
            publish_atomic(self.root, codec.encoded(self.request), name="request.json", sha256=self.digest)
        return replace(spec, argv=(*spec.argv, str(self.root / "request.json"), self.digest, str(number)))

    def verify(self, node, record, accept, *, install):
        if self.root is None:
            if node.receipt is None:
                return {}
            return {"receipt": dict(path=node.receipt, sha256=SourceFence.capture(node.receipt).sha256)}
        directory = self.root / str(record.attempt)
        receipt = decode_document(read_document(directory / "completion.json", 4096)[0])
        check.require(receipt["request"] == self.digest and receipt["key"] == self.spec.node_key
                      and receipt["attempt"] == record.attempt, "worker result belongs to another request")
        expected = check.sha256(receipt["tree"], where="output digest")
        output = directory / "result"
        if install and self.spec.operation not in PRIVATE:
            ArtifactStore(directory).install(directory / "stage", "result", expected)
        else:
            check.require(tree_digest(output) == expected, "output tree changed")
        outputs = dict(accept(self.spec.operation, self.request["spec"], output))
        check.require(outputs, "empty stage acceptance")
        for role, ref in outputs.items():
            check.string(role, where="output role")
            path = Path(ref["path"])
            check.require(path.is_absolute() and path.is_relative_to(output) and path.resolve() == path
                          and SourceFence.capture(path).sha256 == ref["sha256"], f"invalid {role} output")
        return outputs | {"tree": dict(path=str(output), sha256=expected)}


class CampaignGraph:
    @classmethod
    def pact(cls, arms, canary, build, *, until="verify", routed=False, **kwargs):
        check.require(until in TARGETS, "unknown target")
        edges = _pact_edges(arms, canary, routed)
        required = {until}
        for name in reversed(edges):
            if name in required:
                required.update(edges[name])
        check.require(required <= edges.keys(), "missing canary")
        return cls({n: replace(build(n), after=edges[n]) for n in edges if n in required}, **kwargs)

    def __init__(self, nodes, *, root=None, prepare=None, accept=None):
        check.require(bool(nodes), "empty campaign")
        check.require((root is None) == (prepare is None) == (accept is None), "incomplete stage contract")
        self.root, self.prepare, self.accept = root, prepare, accept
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
            digest = codec.sha256(request)
            argv = ("python3", "-B", "-m", "prismaquant.pact_campaign", "run", "--worker", stage)
        else:
            argv = node.argv
            digest = codec.sha256(dict(name=name, argv=argv, receipt=node.receipt))
        key = compute_node_key(stage, digest, pins)
        spec = JobSpec(key, argv, node.resource_req, after, operation=stage if request else None)
        return BoundJob(spec, digest, pins, request, self.root / key if request else None)
