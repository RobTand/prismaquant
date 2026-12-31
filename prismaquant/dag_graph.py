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
    #: A parent whose host holds state on local storage. The node runs there, before new work.
    colocate: str | None = None
    cache_group: str | None = None
    #: Wait for one acceptance. These nodes supply no input pins.
    any_after: tuple[str, ...] = ()
    #: A private stage can verify its immutable inputs outside the admission lock.
    verify_inputs: Callable[[dict], None] | None = None
    #: Bind the worker contract separately when two graphs share a public stage name.
    operation: str | None = None


def stage_of(name):
    return name.partition("[")[0]


def tier_node(stage, *labels):
    """Name a Stage 3 node by its optional tier and case: ``tier_node("solve", "fp8", "a") == "solve[fp8.a]"``."""
    label = ".".join(filter(None, labels))
    return f"{stage}[{label}]" if label else stage


def stage3_joins(stage3):
    """The Stage 3 nodes that only join other nodes, for a ``{tier or None: cases}`` layout."""
    joins = {tier_node("solve", tier) for tier, cases in stage3.items() if len(cases) > 1}
    return joins if None in stage3 else joins | {"price", "solve", "report"}


def _stage3_edges(edges, stage3, default):
    """Price, solve and report each tier independently. Solve each case of a multi-case tier, then join them.

    The key ``None`` is the untiered layout. A tiered layout adds ``price``, ``solve`` and ``report``
    joins over all tiers. Returns the price and solve nodes of the default tier.
    """
    for tier, cases in stage3.items():
        price, solve, report = (tier_node(stage, tier) for stage in ("price", "solve", "report"))
        parts = tuple(tier_node("solve", tier, case) for case in cases) if len(cases) > 1 else ()
        edges[price] = ("plan", "stage1", "stage2")
        edges.update(dict.fromkeys(parts, (price, "stage2")))
        edges[solve] = (price, "stage2", *parts)
        edges[report] = (price, solve)
    if None not in stage3:
        check.require(default in stage3, "unknown default tier")
        for stage in ("price", "solve", "report"):
            edges[stage] = ("plan", *(tier_node(stage, tier) for tier in stage3))
    return tier_node("price", default), tier_node("solve", default)


CAPTURES = ("capture-routes", "capture", "capture-mtp")


def _capture_group_edges(edges, groups):
    """Run each capture once per complete sequence group. The stage itself then joins and checks its groups.

    Every consumer keeps its edge to the join, so no job reads a part of the calibration population.
    """
    check.require(groups.keys() <= edges.keys() & set(CAPTURES), "sequence groups need a planned capture stage")
    for stage, names in groups.items():
        check.require(len(names) > 1 and len(set(names)) == len(names) and all(stage_of(n) == stage != n for n in names),
                      f"{stage} needs at least two distinct sequence groups")
        edges.update(dict.fromkeys(names, edges[stage]))
        edges[stage] = (*edges[stage], *names)


def _pact_edges(arms, canary, routed, wire_embedding=False, mtp=False, stage3=None, default=None, capture_groups=None):
    edges = {"plan": ()}
    if routed:
        edges["capture-routes"] = ("plan",)
    draw = tuple(edges)
    edges["capture"] = draw
    edges["wire"] = (*draw, "capture")
    if wire_embedding:
        edges["wire-embedding"] = ("plan",)
    if mtp:
        edges["capture-mtp"] = draw
        edges["wire-mtp"] = (*draw, "capture-mtp")
    if capture_groups:
        _capture_group_edges(edges, capture_groups)
    body = (*draw, "capture", "wire")
    edges["stage1"] = body
    common = (*body, "capture-mtp", "wire-mtp") if mtp else body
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
        edges["stage2"] = (*body, "stage1", "canary", "placements",
                           *(f"{stage}[{arm}]" for arm in arms for stage in ("export-arm", "measure")))
    stage3 = stage3 or {None: ()}
    price, solve = _stage3_edges(edges, stage3, default)
    # Selection checks each arm against its own tier, and packaging reads the selected tier: both read the joins.
    edges.update(stage4=(*draw, "stage2", price, solve), select=("stage2", "price", "solve", "stage4"),
                 package=("plan", "report", "select"), verify=("package",))
    return edges, draw, common


@dataclass(frozen=True)
class BoundJob:
    spec: JobSpec
    digest: str
    inputs: dict
    request: dict | None
    root: Path | None
    store: object
    request_name: str = "request.json"
    logical: "BoundJob | None" = None
    final_cgroup_peak: int | None = None

    def accepted(self, outputs):
        # Preserve provenance even when two requests produce the same bytes.
        return outputs | {"@result": dict(sha256=self.spec.node_key)}

    def on_hosts(self, node, number, chosen):
        if node.bind_host is None and node.resource_req.host_limit_bytes is None:
            return self
        check.require(self.request is not None and len(chosen) == node.resource_req.nodes,
                      "host binding requires a request and selected hosts")
        check.require(not node.resource_req.eligible_hosts or set(chosen) <= set(node.resource_req.eligible_hosts),
                      "host binding outside eligible_hosts")
        request = deepcopy(self.request)
        if node.bind_host:
            request = node.bind_host(request, chosen)
        req = node.resource_req.on(chosen[0])
        if req.host_limit_bytes is not None:
            request["limits"] = dict(host_limit_bytes=req.host_limit_bytes, vram_limit_bytes=req.vram_limit_bytes,
                                     memory_gib=req.memory_gib)
        check.require(isinstance(request, dict) and request.get("name") == self.request["name"],
                      "host binding changed the node name")
        if codec.encoded(request) == codec.encoded(self.request):
            return self  # The host adds nothing, so the attempt uses the logical request.
        digest = bytes_sha256hex(codec.encoded(request) + b"\n")
        return replace(self, request=request, digest=digest, request_name=f"request-{number}.json", logical=self)

    def publish_request(self):
        if self.root is None:
            return
        logical = self.logical or self
        self.store.publish_request(self.root, logical.request, logical.digest)
        if self.logical:
            path = self.root / self.request_name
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
    def pact(cls, arms, canary, build, *, until="verify", routed=False, rows=None, teacher=None,
             row_parents=None, stage4_arms=None, wire_embedding=False, mtp=False, stage3=None, default_tier=None,
             capture_groups=None, **kwargs):
        """``stage3`` maps each tier (``None`` when untiered) to its cases. ``stage4_arms`` maps a Stage 4 row to
        its ``kind``, optional ``price`` and ``solve`` nodes, and optional ``export`` tuple: the parents, beyond the
        wire inputs, of the CPU ``export-stage4`` row that exports its checkpoint. ``capture_groups`` maps a capture
        stage to its sequence group rows.
        """
        check.require(until in TARGETS, "unknown target")
        edges, draw, common = _pact_edges(arms, canary, routed, wire_embedding, mtp, stage3, default_tier, capture_groups)
        price, solve = edges["stage4"][-2:]
        for stage, names in (rows or {}).items():
            parents = edges[stage]
            if stage == "stage4":
                kinds = {n: (stage4_arms or {}).get(n, {}).get("kind", n[7:-1]) for n in names}
                teacher = teacher or next((n for n in names if kinds[n] == "teacher"), "stage4[teacher]")
                check.require(teacher in names, "missing teacher")
            for name in names:
                deps = parents
                if stage == "stage4":
                    # The teacher needs only the draw. It runs while the body is still being measured.
                    deps = draw
                    arm = (stage4_arms or {}).get(name, {})
                    if name != teacher:
                        deps = (*draw, "stage2", arm.get("price", price),
                                *(() if kinds[name] == "uniform" else (arm.get("solve", solve),)), teacher)
                    if arm.get("export") is not None:
                        export = "export-" + name
                        edges[export] = (*common, *arm["export"])
                        deps = tuple(dict.fromkeys((*deps, export, *arm["export"])))
                edges[name] = (row_parents or {}).get(name, deps)
            edges[stage] = ("plan", *names)
        if wire_embedding:
            for stage in ("wire", "stage1"):
                edges[stage] += ("wire-embedding",)
        required = {until}
        if until == "stage1":
            required.add("wire")
        for name in reversed(tuple(TopologicalSorter(edges).static_order())):
            if name in required:
                check.require(name in edges, "missing canary or dependency")
                required.update(edges[name])
        return cls({n: replace(build(n), after=parents) for n, parents in edges.items() if n in required}, **kwargs)

    def __init__(self, nodes, *, root=None, prepare=None, accept=None, store=None, expansion=None):
        check.require(bool(nodes), "empty campaign")
        check.require((root is None) == (prepare is None) == (accept is None) == (store is None), "incomplete stage contract")
        self.root, self.prepare, self.accept, self.store = root, prepare, accept, store
        self.expansion, self.expanded_from = expansion, None
        self.published_expansion = {}
        check.require(expansion is None or isinstance(expansion, tuple) and len(expansion) == 2
                      and expansion[0] in nodes and callable(expansion[1]), "invalid expansion barrier")
        self.nodes = self._initial = self._ordered(nodes)
        self._extra = {}
        self.parents = {name: tuple(node.after) for name, node in self.nodes.items()}

    @staticmethod
    def _ordered(nodes):
        order = TopologicalSorter()
        for name, node in nodes.items():
            check.require(isinstance(node, Node), f"{name}: invalid node")
            parents = node.after
            check.string(name, where="node", pattern=re.compile(r"[\w.-]+(?:\[[\w.-]+\])?"))
            check.require(isinstance(nodes[name].any_after, tuple), f"{name} needs a tuple for any_after")
            deps = (*parents, *nodes[name].any_after)
            check.require(len(set(deps)) == len(deps) and set(deps) <= nodes.keys(),
                          f"{name} has duplicate or missing dependencies")
            order.add(name, *deps)
            check.require(nodes[name].colocate in (None, *parents), f"{name} must run on the host of one of its parents")
            if nodes[name].cache_group is not None:
                check.string(nodes[name].cache_group, where="cache_group")
        return {n: nodes[n] for n in order.static_order()}

    def expand(self, accepted):
        """Append the descendants of one accepted barrier. Its pinned output fully determines the extension."""
        check.require(self.expansion is not None, "no expansion policy")
        barrier, derive = self.expansion
        check.require("@result" in accepted.get(barrier, {}), "unaccepted expansion barrier")
        receipt = accepted[barrier]
        for ref in receipt.values():
            check.sha256(check.mapping(ref, where="barrier output").get("sha256"), where="expansion input")
        pin = codec.sha256(receipt)
        key = receipt["@result"]["sha256"]
        check.require(self.published_expansion.get(key, pin) == pin, "status expanded_from differs from the accepted barrier")
        if self.expanded_from is not None:
            check.require(pin == self.expanded_from, "changed expansion input")
            return ()
        extra = derive(deepcopy(receipt))
        check.require(isinstance(extra, dict) and extra and self.nodes.keys().isdisjoint(extra), "empty or conflicting expansion")
        ordered = self._ordered(self.nodes | extra)
        descendants = {barrier}
        for name in ordered:
            if name in extra:
                node = extra[name]
                check.require(not descendants.isdisjoint(node.after) or node.any_after and descendants.issuperset(node.any_after),
                              f"{name}: expansion bypasses {barrier}")
                descendants.add(name)
        added = {n: ordered[n] for n in ordered if n in extra}
        self._extra = added
        self.nodes = self._initial | added
        self.parents.update((n, tuple(v.after)) for n, v in added.items())
        self.expanded_from = pin
        return tuple(added)

    def walk(self, accepted, on_expand=None):
        """A controller or preview accepts each result before this iterator advances."""
        yield from self._initial.items()
        if self.expansion and self.expansion[0] in accepted:
            added = self.expand(accepted)
            if added and on_expand:
                on_expand(self)
            yield from self._extra.items()

    def bind(self, name, bound, accepted):
        node = self.nodes[name]
        pins = dict(node.input_pins)
        parents = {p: accepted[p] for p in node.after}
        for parent, refs in parents.items():
            for role, ref in refs.items():
                label = f"{parent}/{role}"
                check.require(label not in pins, "duplicate input pin")
                pins[label] = ref["sha256"]
        stage = node.operation or stage_of(name)
        after = tuple(bound[p].spec.node_key for p in parents)
        request = None
        if self.prepare:
            request = dict(schema="prismaquant.pact_job.v1", name=name, spec=self.prepare(name, parents))
            if node.operation:
                request["operation"] = stage
            if node.revision is not None:
                check.require(type(node.revision) in (str, int) and str(node.revision).strip(), "invalid revision")
                request["revision"] = node.revision
            digest = codec.sha256(request)
        else:
            digest = codec.sha256(dict(name=name, argv=node.argv, receipt=node.receipt))
        key = compute_node_key(stage, digest, pins)
        spec = JobSpec(key, node.argv, node.resource_req, after, operation=stage if request else None)
        return BoundJob(spec, digest, pins, request, self.root / key if request else None, self.store)
