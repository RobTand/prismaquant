"""Compile campaign definitions into immutable jobs in dependency order."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from graphlib import TopologicalSorter
from pathlib import Path
import re
from types import MappingProxyType

from .contract_checks import strict_json_loads
from .dag_protocol import JobSpec, ResourceReq, check, compute_node_key
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from .staged_manifest import read_document


@dataclass(frozen=True)
class Node:
    argv: tuple[str, ...]
    after: tuple[str, ...] = ()
    resource_req: ResourceReq = ResourceReq()
    input_pins: Mapping[str, str] = field(default_factory=dict)
    receipt: str | None = None


def _pact_edges(arms, canary):
    check.require(len(arms) == len(set(arms)) >= 2 and canary in arms, "need a canary and distinct full arms")
    edges = {}
    for arm in arms:
        check.string(arm, where="arm", pattern=re.compile(r"[\w.-]+"))
        export = f"export-arm[{arm}]"
        edges[export] = () if arm == canary else ("mixed-placements",)
        edges[f"stage2[{arm}]"] = (export,)
    edges["join-canary"] = (f"stage2[{canary}]",)
    edges["live-embedding-residency"] = ("join-canary",)
    edges["mixed-placements"] = ("live-embedding-residency",)
    edges["join-stage2-all"] = tuple(f"stage2[{arm}]" for arm in arms)
    previous = "join-stage2-all"
    for name in ("price", "solve", "report", "stage4", "select", "package"):
        edges[name] = (previous,)
        previous = name
    return edges


def stage_of(name: str) -> str:
    return name.partition("[")[0]


class CampaignGraph:
    @classmethod
    def pact(cls, arms: Sequence[str], canary: str, build: Callable[[str], Node], **kwargs):
        """Supply stage commands and resources. The graph owns the mandatory edges."""
        nodes = {}
        for name, parents in _pact_edges(arms, canary).items():
            node = build(name)
            nodes[name] = replace(node, after=parents + node.after)
        return cls(nodes, **kwargs)

    def __init__(self, nodes: Mapping[str, Node], *, input_pins: Mapping[str, str] | None = None):
        check.require(bool(nodes), "empty campaign")
        edges = {name: tuple(n.after) for name, n in nodes.items()}
        for name, parents in edges.items():
            check.string(name, where="node", pattern=re.compile(r"[\w.-]+(?:\[[\w.-]+\])?"))
            check.require(len(set(parents)) == len(parents) and set(parents) <= nodes.keys(),
                          f"{name} has duplicate or missing dependencies")
        order = tuple(TopologicalSorter(edges).static_order())
        joins = {}
        if {"join-canary", "join-stage2-all"} & nodes.keys():
            arms = {n: n.removeprefix("stage2[").removesuffix("]") for n in nodes if n.startswith("stage2[")}
            candidates = [arms[n] for n in edges.get("join-canary", ()) if n in arms]
            check.require(len(candidates) == 1, "join-canary requires exactly one Stage 2 arm")
            canary = candidates[0]
            for name, parents in _pact_edges(tuple(arms.values()), canary).items():
                check.require(name in edges and set(parents) <= set(edges[name]), f"missing PACT edge for {name}")
            joins = {"join-canary": frozenset([canary]), "join-stage2-all": frozenset(arms.values())}
        self.joins = MappingProxyType(joins)
        specs, receipts = {}, {}
        for name in order:
            node = nodes[name]
            if stage_of(name) == "export-arm":
                check.require(node.resource_req.output_bytes > 0, "declare export-arm output_bytes")
            if name in self.joins:
                check.require(node.receipt is not None, f"{name} needs the Stage 2 protocol.json receipt")
            if node.receipt is not None:
                path = Path(check.absolute_posix_path(node.receipt, where="receipt"))
                check.require(path not in receipts.values(), "nodes cannot share a receipt")
                receipts[name] = path
            pins = dict(check.mapping(input_pins, where="input_pins")) if input_pins is not None else {}
            check.mapping(node.input_pins, where=f"{name} pins")
            check.require(not pins.keys() & node.input_pins.keys(), "duplicate input pin")
            pins.update(node.input_pins)
            for label, digest in pins.items():
                check.string(label, where="pin")
                check.sha256(digest, where=label)
            parents = {p: specs[p].node_key for p in edges[name]}
            digest = DIRECT_ASCII_STRICT.sha256(dict(name=name, argv=node.argv, receipt=node.receipt,
                                                     resources=asdict(node.resource_req)))
            key = compute_node_key(stage_of(name), digest, {"inputs": pins, "after": parents})
            specs[name] = JobSpec(key, node.argv, node.resource_req, tuple(parents.values()))
        self.specs = MappingProxyType(specs)
        self.parents = MappingProxyType(edges)
        self.receipts = MappingProxyType(receipts)

    def select(self, *, only_stage=(), only_node=()) -> tuple[str, ...]:
        stages, names = set(only_stage), set(only_node)
        check.require(stages <= set(map(stage_of, self.specs)) and names <= self.specs.keys(), "unknown stage or node")
        return tuple(n for n in self.specs if (not stages or stage_of(n) in stages) and (not names or n in names))

    def plan(self, **filters) -> list[str]:
        lines = []
        for name in self.select(**filters):
            spec = self.specs[name]
            req = spec.resource_req
            size = f" {req.output_bytes} B on {req.filesystem}" if req.output_bytes else ""
            lines.append(f"{name} <- {', '.join(self.parents[name]) or '-'}  {spec.node_key}{size}")
        return lines

    def receipt_digest(self, name: str) -> str | None:
        if name not in self.receipts:
            return None
        raw, _ = read_document(self.receipts[name], 16 << 20)
        if name in self.joins:
            doc = strict_json_loads(raw, duplicate=ValueError, constant=ValueError)
            check.require(isinstance(doc, dict) and isinstance(doc.get("arms"), dict)
                          and doc["arms"].keys() == self.joins[name], f"{name} has the wrong arm roster")
        return bytes_sha256hex(raw)
