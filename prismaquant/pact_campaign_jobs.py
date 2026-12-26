"""Write measurement job inputs without opening a CUDA device or starting vLLM."""
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from functools import partial
from itertools import groupby, pairwise, permutations, product
from math import ceil, inf, isfinite
from os.path import commonpath
from pathlib import Path
import re

from .campaign_container_spec import PACT_CAPTURE_STAGES, PACT_HOST_STAGES, PACT_MODULE, PACT_PRODUCER_STAGES, PACT_PROTECTED_TARGETS, PACT_SERVING_STAGES
from .campaign_container_spec import mount_paths_overlap, pact_built_extensions_mount, pact_cached_producer_mount, pact_container_environment, pact_tessera_mount
from .campaign_container_spec import canonical_absolute, require_unwritable_rust_engines, validate_container, validate_pact_mounts
from .wire_producer_contract import wire_producer_images
from .pact_embedding import is_raw_embedding_format
from .digests import DIRECT_ASCII_STRICT as codec, is_sha256hex
from .io_engine import DigestVerifyPool, _digest_verify_workers, ordered_io_windows
from .rust_engines import fleet_root
from .pact_campaign_plan import (
    WINDOW_POLICY_KEYS, assignment_menus, candidate_format, output_head_tensor, producer_blocks, refinement_blocks, refinement_domain,
    require_wire_damping, require_wire_window_source, structural_edge_id, wire_damping_policy, wire_scale_policy,
    wire_unit_shapes, wire_window_policy,
)
from .pact_campaign_io import INDEX, INTERNAL_PIN_KEYS, SPARK_HOST_FILE, SPARK_PLACEMENT, WIRE_PLACEMENT, X86_PLACEMENT, catalog_roles, lane_bound, placement_feasible, placement_layout, require_plan_serving_image, wire_roles
from .pact_campaign_io import campaign_json, campaign_label, pin, pinned_campaign_contract, read_pin, require, require_body_view, serving_cell_code, shard_suffix, recorded_trace_digests, trace_digests, trace_pins, write
from .pact_campaign_io import expected_wire_producer, require_wire_producer_receipt, routed_hessian_policy, sensitivity_shards_digest, stage1_sequence_batch
from .pact_campaign_io import Stage2TokenWindows, TEACHER_REFERENCE_MODES, stage2_split, owns_lookup, route_capture_input_dirs
from .pact_campaign_io import HOST_ROLE, admitted_host, campaign_experts, effective_image, host_eligibility_file, host_needs, pinned_bytes
from .pact_shard_planner import BUILTIN_FLEET, HostEnvelope, LayerCostProfile, ShardPlan, plan_shards
from .pact_planning_contracts import (
    NumericClass, completion_logit_mask, expected_numeric_class, stage1_decode_always_a16, stage1_token_scope,
)
from .pact_wire_catalog import check_wire_origins, physical_role, physical_wire_copies


def world_size(plan, *declarations):
    world = 1
    for field, alias in (("tensor_parallel", "tp_size"), ("expert_parallel", "ep_size")):
        degree = plan.get(field, 1)
        require(type(degree) is int and degree > 0, f"{field} must be a positive integer")
        for doc in (plan, *declarations):
            for key in (field, alias):
                if key in doc:
                    require(type(doc[key]) is int and doc[key] == degree, f"{key} differs from plan")
        world *= degree
    return world


def execution_order(spec, base, roster):
    ref = spec["execution_order"]
    proof = read_pin(base, ref)
    root = pin(base, ref).path.parent
    plan = read_pin(base, spec["plan_inputs"])
    ranks = proof["ranks"]
    require(plan["topology_sha256"] == spec["topology"]["sha256"]
            and len(ranks) == world_size(plan),
            "execution order has different topology or rank count")
    order = None
    measurement = None
    for rank, files in enumerate(ranks):
        census = read_pin(root, files["census"])
        trials = read_pin(root, files["trials"])
        inputs = census["measurement"]
        require(census["rank"] == rank and census["placement"]["layout"] == "uniform"
                and census["checkpoint_manifest_sha256"] == proof["manifest_sha256"]
                and trials["census_sha256"] == files["census"]["sha256"]
                and trials["measurement"] == inputs and inputs["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                and inputs["split"] == "fit" and measurement in (None, inputs), "different execution order census")
        measurement = inputs
        draws = trials["rows"]
        expected = [(p, i) for p in inputs["phases"] for i in range(inputs["reps"])]
        require(draws and sorted((r["phase"], r["rep"]) for r in draws) == sorted(expected),
                "incomplete execution order trials")
        for row in draws:
            trace = row["order"]
            require(order in (None, trace) and len(trace) == len(roster) and set(trace) == roster,
                    "execution order differs across draws or from topology")
            order = trace
    return order


def _affine_patterns(n, anchors):
    low, mid, high = anchors
    yield tuple((f,) * n for f in anchors)
    # Keep the low canary if possible. Otherwise split the endpoints around a uniform interior.
    for fixed, other in ((low, mid), (mid, low)):
        yield ((fixed,) * n, (high,) * (n // 2) + (other,) * (n - n // 2),
               (other,) * (n // 2) + (high,) * (n - n // 2))
    yield tuple(tuple(anchors[(i + shift) % 3] for i in range(n)) for shift in range(3))


def _affine_cover(costs, anchors, available):
    """Unequal block sizes can require a different permutation at each block."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix, eye, kron
    from .pact_highs import one_solver_thread

    orders = tuple(permutations(anchors))
    columns = csr_matrix([[row[f] for f in order] for row in costs for order in orders])
    one = kron(eye(len(costs)), [[1] * len(orders)])
    with one_solver_thread():
        result = milp([int(order[0] != anchors[0]) for order in orders] * len(costs),
                      integrality=1, bounds=Bounds(0, 1), options={"threads": 1}, constraints=[
                          LinearConstraint(one, 1, 1), LinearConstraint(columns.T, 0, available)])
    if result.status != 2:
        require(result.success, f"affine placement optimization failed: {result.message}")
        selected = result.x.reshape(len(costs), len(orders)).argmax(axis=1)
        yield tuple(zip(*(orders[i] for i in selected)))


def plan_affine_arms(blocks, *, rungs, block_bytes, capacity_bytes, fixed_bytes=0):
    """Assign three measured rates per block within one resident byte budget."""
    from .pact_campaign_roles import format_lane
    from itertools import chain

    require(type(capacity_bytes) is int and capacity_bytes > 0 and type(fixed_bytes) is int and fixed_bytes >= 0,
            "invalid affine capacity or fixed bytes")
    require(isinstance(rungs, (list, tuple)) and len(rungs) >= 3, "affine arms need three distinct rungs")
    lanes = [format_lane(f) for f in rungs]
    require(len({lane[:2] for lane in lanes}) == 1 and all(a[2] < b[2] for a, b in pairwise(lanes)),
            "affine rungs must increase in one family and activation contract")
    require(blocks and isinstance(block_bytes, dict) and len(set(blocks)) == len(blocks)
            and block_bytes.keys() == set(blocks), "invalid affine block byte roster")
    costs = [block_bytes[b] for b in blocks]
    require(all(isinstance(row, dict) and all(type(row.get(f)) is int and row[f] > 0 for f in rungs)
                for row in costs), "missing or invalid affine block bytes")
    available = capacity_bytes - fixed_bytes
    low, high = rungs[0], rungs[-1]
    require(sum(row[low] for row in costs) <= available, "low canary exceeds capacity")
    for i in sorted(range(1, len(rungs)-1), key=lambda i: abs(2*lanes[i][2] - lanes[0][2] - lanes[-1][2])):
        anchors = low, rungs[i], high
        if sum(row[f] for row in costs for f in anchors) > 3 * available:
            continue
        for arms in chain(_affine_patterns(len(blocks), anchors), _affine_cover(costs, anchors, available)):
            if all(sum(row[f] for row, f in zip(costs, arm, strict=True)) <= available for arm in arms):
                require(all(set(column) == set(anchors) for column in zip(*arms)), "incomplete affine anchors")
                return arms
    raise ValueError("no three affine arms fit the resident capacity")


def plan_placements(spec, base, output):
    """Expand explicit patterns and synthesize matched Stage 2 placements."""
    topology = read_pin(base, spec["topology"])
    blocks = placement_blocks(spec, base, topology)
    domain = refinement_domain(spec, base, topology, serving_image=spec.get("image"))
    assignments, placements = {}, _Placements()
    for name, policy in spec.get("arms", {}).items():
        campaign_label(name)
        pattern = policy["pattern"]
        width = policy["run_length"]
        require(pattern and type(width) is int and width > 0, "empty placement or invalid run length")
        layout = policy["layout"]
        require(layout in ("uniform", "blocked", "alternating"), "unknown placement")
        require("execution_order" in spec or layout == "uniform" and len(set(pattern)) == 1,
                "mixed placement layout needs the measured execution order")
        assignment = {}
        for i, block in enumerate(blocks):
            choice = pattern[(i // width) % len(pattern)]
            menu = block["candidate_formats"]
            if type(choice) is int:
                require(0 <= choice < len(menu), f"placement menu index outside {block['module']}")
                fmt = menu[choice][1]
            else:
                table = ({f: f for f in set.intersection(*assignment_menus(block, domain).values())}
                         if domain else {})
                table.update(menu)
                fmt = table.get(choice)
                if fmt is None and isinstance(choice, str):
                    try:
                        fmt = table.get(candidate_format(choice))
                    except (KeyError, ValueError):
                        fmt = None
                require(fmt is not None, f"placement choice outside {block['module']}")
            assignment.update(dict.fromkeys(block["members"], fmt))
        assignments[name] = layout, assignment
    for prefix, policy in spec.get("affine_arms", {}).items():
        campaign_label(prefix)
        patterns = plan_affine_arms([b["module"] for b in blocks], **policy)
        for i, pattern in enumerate(patterns, 1):
            name = f"{prefix}-{i}"
            require(name not in assignments, f"duplicate placement {name}")
            # Layout describes the family sequence. Only the rate varies between blocks.
            assignments[name] = "uniform", {u: f for b, f in zip(blocks, pattern, strict=True) for u in b["members"]}
    for prefix, policy in spec.get("synthesize", {}).items():
        campaign_label(prefix)
        require("execution_order" in spec, "mixed placement layout needs the measured execution order")
        for suffix, layout, assignment in _synthesize(blocks, domain, topology, **policy):
            name = f"{prefix}-{suffix}"
            require(name not in assignments, f"duplicate placement {name}")
            assignments[name] = layout, assignment
    require(assignments, "empty placement set")
    for name, (layout, assignment) in assignments.items():
        require_placement(blocks, topology, layout, assignment, name, domain=domain, placements=placements)
    placements.require_submitted_pairs(len(assignments))
    emb = read_pin(base, spec["plan_inputs"]).get("embedding") if "plan_inputs" in spec else None
    arms = {}
    for name, (layout, assignment) in assignments.items():
        if emb and "formats" in emb:
            assignment[emb["owner"]] = emb["reference_format"]
        arms[name] = dict(placement=dict(layout=layout), assignment=write(output, f"{name}.json", codec.encoded(assignment)))
        if domain:
            arms[name]["refinement_domain"] = job_pins(spec["refinement_domain"], base)
        if "execution_order" in spec:
            arms[name]["placement"]["execution_order"] = job_pins(spec["execution_order"], base)
    write(output, "placements.json", codec.encoded(arms))


def placement_blocks(spec, base, topology):
    blocks = {b["module"]: b for b in topology["blocks"]}
    order = execution_order(spec, base, blocks.keys()) if "execution_order" in spec else blocks
    return [blocks[m] for m in order]


def _placement_lane(fmt):
    return fmt.split("_R")[0], fmt.partition("@")[2]


def _fixed_counts(topology):
    from .pact_platform_tiers import format_family

    return Counter(format_family(fmt) if fmt == "BF16" else fmt.split("_R")[0]
                   for fmt in topology.get("fixed_wire_manifest", {}).values() if fmt != "PASSTHROUGH")


def _shared_lanes(per_unit):
    return set.intersection(*({_placement_lane(f) for f in menu} for menu in per_unit.values()))


def _edges(blocks):
    by_name = {b["module"]: b for b in blocks}
    return [structural_edge_id(by_name, a, b) for a, b in pairwise(by_name)]


def _crossings(edges, menus):
    return {(edge, a, b) for edge, (left, right) in zip(edges, pairwise(menus), strict=True)
            for a in left for b in right if a != b}


def _observed_crossings(edges, path):
    return {(e, a, b) for e, (a, b) in zip(edges, pairwise(path), strict=True) if a != b}


def _cycle_cover(edges, families, required, size, minimum):
    """Try to attain the arm lower bound with one repeat on a common edge per arm."""
    n = len(edges) + 1
    frequency = Counter(edges)
    held = tuple(families[i % len(families)] for i in range(n))
    counts = Counter(held)
    candidates = {}
    for cycle in permutations(families):
        path = tuple(cycle[i % len(cycle)] for i in range(n))
        for i, edge in enumerate(edges):
            if frequency[edge] == 1:
                continue
            fit = path[:i+1] + path[i:-1]
            if n % len(cycle) == 2 and Counter(fit) != counts:
                # Replace one family instead of shifting the whole suffix.
                fit = path[:i+1] + path[i:i+1] + path[i+2:]
            if Counter(fit) == counts:
                candidates[fit] = _observed_crossings(edges, fit)
    need = Counter(dict.fromkeys(required, minimum))
    arms = []
    for _ in range(size):
        if not candidates:
            return
        def score(path):
            hits = candidates[path] & need.keys()
            return sum(frequency[e] == 1 for e, _, _ in hits), len(hits)
        best = max(candidates, key=score)
        need -= Counter(candidates.pop(best))
        arms.append(best)
    if not need:
        return [held, *arms]


def _path_cover(edges, menus, required, size, minimum):
    """Select one path per arm through the legal menus. Arm zero has no repeats."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    from .pact_highs import one_solver_thread

    costs, integer, entries, lower, upper = [], [], [], [], []
    def variable(cost=0, *, binary=False):
        costs.append(cost)
        integer.append(int(binary))
        return len(costs) - 1

    def constrain(positive, negative=(), lo=0, hi=0):
        entries.extend((len(lower), j, 1) for j in positive)
        entries.extend((len(lower), j, -1) for j in negative)
        lower.append(lo)
        upper.append(hi)

    frequency = Counter(edges)
    paths, witnesses = [], defaultdict(list)
    for arm in range(size + 1):
        positions = [{f: variable(binary=True) for f in menu} for menu in menus]
        for position in positions:
            constrain(position.values(), lo=1, hi=1)
        for family in sorted(set().union(*menus)):
            used = [p[family] for p in positions if family in p]
            if arm:
                constrain(used, [p[family] for p in paths[0] if family in p])
            else:
                constrain(used, lo=1, hi=inf)
        paths.append(positions)
        repeats, hits = [], defaultdict(list)
        for edge, (left, right) in zip(edges, pairwise(positions), strict=True):
            # Each arc carries the choice at both endpoints. Minimize repeats first,
            # then the number of repeats on edges that occur only once.
            arcs = {}
            for a, b in product(left, right):
                if a != b:
                    arcs[a, b] = variable()
                    hits[edge, a, b].append(arcs[a, b])
                elif arm:
                    arcs[a, b] = variable(size * len(edges) + 1 + (frequency[edge] == 1))
                    repeats.append(arcs[a, b])
            for side, position in enumerate((left, right)):
                for f, choice in position.items():
                    constrain([j for pair, j in arcs.items() if pair[side] == f], [choice])
        if arm:
            constrain(repeats, lo=1, hi=inf)
            for key in sorted(required):
                seen = variable()
                constrain(hits[key], [seen], hi=inf)
                witnesses[key].append(seen)
    for seen in witnesses.values():
        constrain(seen, lo=minimum, hi=inf)
    rows, columns, data = zip(*entries)
    matrix = coo_matrix((data, (rows, columns)), shape=(len(lower), len(costs)))
    with one_solver_thread():
        result = milp(costs, integrality=integer, bounds=Bounds(0, 1), constraints=LinearConstraint(matrix, lower, upper),
                      options={"threads": 1, "mip_rel_gap": 0.})
    if result.status == 2:
        return
    require(result.success, f"Stage 2 placement optimization failed: {result.message}")
    return [tuple(next(f for f, j in p.items() if result.x[j] > .5) for p in path) for path in paths]


def _synthesize(blocks, domain, topology, families, min_edge_arms=1, min_arms=1):
    require(isinstance(families, list) and all(isinstance(f, str) and f for f in families)
            and len(set(families)) == len(families) >= 2, "specify distinct active families")
    require(all(type(n) is int and n > 0 for n in (min_arms, min_edge_arms)), "invalid placement arm minimum")
    choices = []
    for block in blocks:
        units = assignment_menus(block, domain)
        table = {}
        for lane in sorted(_shared_lanes(units)):
            if lane[0] in families:
                table.setdefault(lane[0], {u: min(f for f in menu if _placement_lane(f) == lane)
                                           for u, menu in units.items()})
        require(table, f"no active family at {block['module']}")
        choices.append(table)
    menus = [tuple(table) for table in choices]
    active = sorted(set().union(*menus))
    require(set(active) | _fixed_counts(topology).keys() == set(families) and len(active) >= 2,
            "active families differ from the variable menus and fixed frames")
    edges = _edges(blocks)
    required = _crossings(edges, menus)
    frequency = Counter(edges)
    demand = Counter(edge for edge, _, _ in required)
    require(required and len(edges) >= 2, "no mixed blocked placement")
    lower = max(min_arms, min_edge_arms, ceil(len(required) * min_edge_arms / (len(edges) - 1)),
                *(ceil(n * min_edge_arms / frequency[e]) for e, n in demand.items()))
    paths = None
    if len(active) <= 3 and all(len(menu) == len(active) for menu in menus):
        paths = _cycle_cover(edges, active, required, lower, min_edge_arms)
    if not paths:
        for size in range(lower, max(min_arms, len(required) * min_edge_arms) + 1):
            paths = _path_cover(edges, menus, required, size, min_edge_arms)
            if paths:
                break
    require(paths, f"no matched blocked coverage for {sorted(required)}")
    covered = Counter(key for path in paths[1:] for key in _observed_crossings(edges, path))
    require(all(covered[key] >= min_edge_arms for key in required)
            and all(Counter(path) == Counter(paths[0]) for path in paths), "invalid synthesized placement cover")
    for i, path in enumerate(paths):
        assignment = {u: fmt for table, f in zip(choices, path, strict=True) for u, fmt in table[f].items()}
        yield (f"fit-{i}" if i else "gate"), ("blocked" if i else "alternating"), assignment


class _Placements:
    def __init__(self):
        self.fit = defaultdict(list)
        self.held = {}
        self.required = set()
        self.covered = set()
        self.feasible = set()

    def add(self, blocks, menus, families, counts, layout):
        edges = _edges(blocks)
        active = frozenset(counts)
        self.required.update(_crossings(edges, [menu & active for menu in menus]))
        if layout == "blocked":
            self.fit[active].append(counts)
            self.covered.update(_observed_crossings(edges, families))
        else:
            require(active not in self.held, f"duplicate alternating placement for {sorted(active)}")
            self.held[active] = counts

    def require_submitted_pairs(self, arm_count):
        for active, counts in self.held.items():
            partners = self.fit.get(active)
            if partners:
                require(counts in partners, "held-out family counts differ from submitted fit")
        missing = self.required - self.covered
        # A lone gate arm is a separate held-out measurement. It never supplies fit evidence.
        if missing and (self.fit or arm_count > 1):
            raise ValueError(f"missing {len(missing)}/{len(self.required)} Stage 2 cross-family edges in fit arms. "
                             f"Add blocked placements for {sorted(missing)}")


def require_placement(blocks, topology, layout, assignment, name, *, domain=None, placements=None):
    require(assignment.keys() == {unit for block in blocks for unit in block["members"]},
            f"{name}: placement assignment differs from the topology roster")
    menus, families = [], []
    for block in blocks:
        per_unit = assignment_menus(block, domain)
        contracts = {_placement_lane(assignment[u]) for u in per_unit}
        require(len(contracts) == 1 and all(assignment[u] in menu for u, menu in per_unit.items()),
                f"{name}: assignment outside {block['module']}")
        if layout != "uniform":
            menus.append(frozenset(family for family, _ in _shared_lanes(per_unit)))
        families.append(contracts.pop()[0])
    require(placement_layout(families) == layout, f"{name}: layout differs from the selected families")
    counts = Counter(families)
    fixed = _fixed_counts(topology)
    if layout == "uniform":
        require(len(counts.keys() | fixed.keys()) == 1,
                f"{name}: fixed frames differ from the uniform bootstrap family")
    else:
        key = tuple(menus), frozenset(counts.items())
        if placements is None or key not in placements.feasible:
            require(placement_feasible(menus, counts=counts),
                    f"{name}: no blocked and alternating placements with equal family counts in the measured order")
        if placements is not None:
            placements.feasible.add(key)
            placements.add(blocks, menus, families, counts + fixed, layout)
    return layout, counts + fixed


def stage2_placement(spec, base, topology, assignment, name, *, placements=None):
    placement = spec.get("placement")
    require(isinstance(placement, dict) and "layout" in placement, f"{name}: missing Stage 2 placement")
    layout = placement["layout"]
    ordered = "execution_order" in placement
    require(layout == "uniform" or ordered, "mixed measurement needs the bootstrap execution order")
    blocks = placement_blocks(spec | placement, base, topology)
    domain = refinement_domain(spec, base, topology, serving_image=spec.get("image"))
    if "plan_inputs" in spec and (emb := read_pin(base, spec["plan_inputs"]).get("embedding")) and "formats" in emb:
        assignment = dict(assignment)
        require(assignment.pop(emb["owner"], None) == emb["reference_format"], "different Stage 2 embedding reference")
    result = require_placement(blocks, topology, layout, assignment, name, domain=domain, placements=placements)
    return result, tuple(block["module"] for block in blocks) if ordered else None


def _check_stage2_windows(base, common, requests):
    keys = {"fit_ids", "gate_ids"}
    if not any((keys | {"phases"}) & request.keys() for request in requests):
        return
    require(all(keys <= request.keys() for request in requests), "Stage 2 requires fit_ids and gate_ids pins")
    refs = {split: requests[0][f"{split}_ids"] for split in ("fit", "gate")}
    require(all(request[f"{split}_ids"] == ref for request in requests for split, ref in refs.items()),
            "Stage 2 arms use different fit_ids or gate_ids pins")
    windows = Stage2TokenWindows.from_pins(base, refs)
    for request in requests:
        windows.add(stage2_split(request["placement"]["layout"]), request.get("phases"))
    if "phases" in common:
        for split in refs.keys() - windows.coordinates.keys():
            windows.add(split, common["phases"])


def job_pins(value, base, *, directories=None):
    if isinstance(value, list):
        return [job_pins(item, base, directories=directories) for item in value]
    if isinstance(value, dict):
        if "path" in value and "sha256" in value or value.keys() in INTERNAL_PIN_KEYS:  # A container mounts both.
            path = (base / value["path"]).resolve()
            if directories is not None:
                directories.add(path.parent)
            return dict(value, path=str(path))
        return {key: job_pins(item, base, directories=directories) for key, item in value.items()}
    return value


def _layer_parts(shards, plan, count=None):
    layers, head, scored = defaultdict(list), [], set()
    tensor = output_head_tensor(plan)
    for block, shard in shards:
        name = block["module"]
        index = block.get("layer_index", plan.get("stacks", {}).get(name, {}).get("layer"))
        if tensor and plan.get("source_keys", {}).get(name) == tensor:
            if count is not None:
                require(index is None or type(index) is int and index == count, "head differs from the layer roster")
                index = count
            (head if index is None else layers[index]).append(shard)
        else:
            if index is None and (match := re.search(r"(?:^|\.)layers\.(\d+)\.", name)):
                index = int(match[1])
            require(type(index) is int and index >= 0, f"missing layer index for {name}")
            require(count is None or index < count, "Stage 1 layer profiles differ from the bundle roster")
            layers[index].append(shard)
        if name not in plan.get("fixed_members", {}):
            scored.add(index)
    return layers, head, scored


def _bundle(layers, span, prefix, chunk):
    return f"{prefix}-chunk-{chunk}-l{span[0]}-{span[-1]}", [shard for layer in span for shard in layers[layer]]


def _layer_bundles(shards, width, plan, prefix):
    layers, head, _ = _layer_parts(shards, plan)
    if head:
        last_layer = max(layers, default=-1)
        if prefix == "wire":
            last_layer = max(last_layer, max((s["layer"] for s in plan["stacks"].values() if "layer" in s), default=-1))
        layers[last_layer + 1] = head
    for chunk, (_, indices) in enumerate(groupby(sorted(layers), key=lambda layer: layer // width)):
        yield _bundle(layers, list(indices), prefix, chunk)


def plan_stage1_bundles(shards, plan, layers, hosts, *, head=None, **memory):
    """Match the requested work to decoder profiles. An empty repair roster needs no B2 jobs."""
    count = len(layers)
    parts, _, scored = _layer_parts(shards, plan, count)
    if not parts:
        return ShardPlan((), 0.), ()
    if count in parts and head is None:
        # Legacy profiles include the head score in the last decoder profile.
        if count - 1 in parts:
            parts[count - 1].extend(parts.pop(count))
            if count in scored:
                scored.remove(count)
                scored.add(count - 1)
        else:
            require(count, "head needs decoder profiles")
            head = LayerCostProfile(0, 0, layers[-1].score_s, layers[-1].score_workspace_bytes)
    schedule = plan_shards(layers, hosts, head=head, score_layers=sorted(scored),
                           fixed_layers=sorted(parts.keys() - scored), **memory)
    indices = sorted(parts)
    return schedule, tuple(_bundle(parts, [j for j in indices if s.first <= j <= s.last], "b2", i)
                           for i, s in enumerate(schedule.shards))


def _planned_bundles(spec, base, shards, plan, fleet):
    profile = read_pin(base, spec["stage1_planning"])
    require(profile.pop("plan_inputs_sha256", None) == spec["plan_inputs"]["sha256"],
            "Stage 1 profiles belong to a different plan")
    layers = [LayerCostProfile(**item) for item in profile.pop("layers")]
    hosts = [HostEnvelope(**item) for item in profile.pop("hosts")]
    needs = {} if fleet is BUILTIN_FLEET else host_needs(plan, spec, "stage1", base=base)
    admitted = {h.host: h for h in fleet.admitted("probe", **needs)}
    require(all(h.name in admitted for h in hosts), "ineligible Stage 1 host")
    # A new host cannot claim more memory than its qualification measured.
    require(all(h.name in BUILTIN_FLEET or h.uma == admitted[h.name].uma and h.device_bytes <= admitted[h.name].device_bytes
                and h.host_bytes <= admitted[h.name].host_bytes and (h.host_bytes or not admitted[h.name].host_bytes)
                for h in hosts), "Stage 1 host exceeds its measured memory")
    if "head" in profile:
        profile["head"] = LayerCostProfile(**profile["head"])
    schedule, bundles = plan_stage1_bundles(shards, plan, layers, hosts, **profile)
    for shard, (name, bundle) in zip(schedule.shards, bundles, strict=True):
        yield name, bundle, shard


CAPTURE_GROUP_SCHEMA = "prismaquant.capture_group.v1"
CAPTURE_READY_SCHEMA = "prismaquant.capture_ready.v1"
#: The capture operations whose worker honors ``measurement.sequence_group`` and has a ``join-<operation>`` stage.
#: A worker that ignores the field captures the whole draw once per group. The change that adds the worker support
#: adds the operation here.
SEQUENCE_GROUP_OPERATIONS = frozenset()


def sequence_rows(base, ref):
    """The sequence count of a pinned token file, from its safetensors header."""
    raw = pinned_bytes(base, ref)
    stop = 8 + int.from_bytes(raw[:8], "little")
    require(8 < stop <= len(raw), "invalid token file header")
    shape = campaign_json(raw[8:stop])["input_ids"]["shape"]
    require(isinstance(shape, list) and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape), "invalid token file shape")
    return shape[0]


def capture_groups(operation, count, plan, measurement, base):
    """Partition the calibration population of a capture into ``count`` runs of complete decoder batches."""
    batch = campaign_experts(plan)[1]
    splits = ("fit", "gate") if operation == "capture-routes" else ("fit",)
    population = {split: sequence_rows(base, measurement[f"{split}_ids"]) for split in splits}
    batches = {split: ceil(rows / batch) for split, rows in population.items()}
    most = min(batches.values())  # Every group needs a nonempty range of each split.
    require(type(count) is int and 2 <= count <= most,
            f"{operation}: sequence_groups must be an integer from 2 to {most} complete batches")
    return [dict(index=i, count=count, sequence_batch=batch, population=population, rows={
        split: [min(population[split], batch * (n * j // count)) for j in (i, i + 1)] for split, n in batches.items()})
        for i in range(count)]


def capture_draw(request, base):
    """Identify everything that all groups of one capture share, with the effective image."""
    shared = {k: v for k, v in request["measurement"].items() if k != "sequence_group"}
    image = effective_image(read_pin(base, request["plan_inputs"]), request, "capture-hessians", base=base)
    return codec.sha256([request["plan_inputs"]["sha256"], request["topology"]["sha256"], shared, image,
                         request.get("environment", {}).get("sha256")])


def capture_owners(operation, plan, topology):
    """The owners whose complete population a capture must hold, in plan order."""
    if operation == "capture-routes":
        return list(plan["stacks"])
    if operation == "capture-mtp-hessians":
        return list(plan["mtp_plan"]["members"])
    return list(_block_index(producer_blocks(plan, topology)))


def capture_ready_records(operation, request, base, outputs):
    """Check the whole population of a grouped capture. Return the readiness record of each owner in plan order.

    A record pins the group partials of its owner and the joined outputs that a downstream shard must use.
    """
    plan, topology = (read_pin(base, request[k]) for k in ("plan_inputs", "topology"))
    groups = [read_pin(base, ref) for ref in request["groups"]]
    draw = capture_draw(request, base)
    wanted = [group | dict(draw=draw) for group in capture_groups(operation, len(groups), plan, request["measurement"], base)]
    require([g["schema"] for g in groups] == [CAPTURE_GROUP_SCHEMA] * len(groups)
            and [g["sequence_group"] for g in groups] == wanted, f"{operation}: absent, repeated, reordered or foreign sequence group")
    require(all(g["numeric_class"] for g in groups) and len({codec.sha256(g["numeric_class"]) for g in groups}) == 1,
            f"{operation}: sequence groups ran different numeric classes")
    owners = capture_owners(operation, plan, topology)
    require(all(g["owners"].keys() == set(owners) for g in groups), f"{operation}: a sequence group has another owner roster")
    require(all(row["rows"] == g["sequence_group"]["rows"] for g in groups for row in g["owners"].values()),
            f"{operation}: an owner misses a part of its sequence group")
    return {owner: dict(schema=CAPTURE_READY_SCHEMA, operation=operation, owner=owner, draw=draw,
                        population=wanted[0]["population"], outputs=outputs,
                        groups=[dict(record=ref, partial=group["owners"][owner]["partial"])
                                for ref, group in zip(request["groups"], groups, strict=True)]) for owner in owners}


def _bundled_wire_pins(root):
    parent = root / "wire-bundles"
    require(not parent.is_symlink(), "bundle output directory must not be a symlink")
    pins = {}
    for bundle in sorted(parent.glob("wire-chunk-*")):
        require(not bundle.is_symlink(), "wire bundle must not be a symlink")
        pinfile = bundle / "bundle.pin.json"
        require(not pinfile.is_symlink() and not (bundle / "bundle.json").is_symlink(), "wire bundle pin must be local")
        manifest = campaign_json(pinfile.read_bytes())
        require(manifest["path"] == "bundle.json", "invalid wire bundle pin")
        for ref in read_pin(bundle, manifest)["shards"]:
            relative = Path(ref["path"])
            require(len(relative.parts) == 2 and relative.name == "wire-shard.json"
                    and str(relative) == ref["path"], "invalid bundled wire path")
            suffix = campaign_label(relative.parts[0])
            directory = bundle / suffix
            require(not directory.is_symlink() and suffix not in pins, "ambiguous bundled wire shard")
            pinfile = directory / "wire-shard.pin.json"
            require(not pinfile.is_symlink() and not (directory / relative.name).is_symlink(), "wire shard pin must be local")
            local = campaign_json(pinfile.read_bytes())
            require(ref == dict(local, path=str(relative)) and local["path"] == relative.name,
                    "wire shard differs from its bundle pin")
            pins[suffix] = directory, local
    return pins


def _wire_mount_roots(wires, blocked):
    """Find the deepest common directory in each branch below a blocked parent."""
    ceilings = {p for path in blocked for p in (path, *path.parents)}
    branches = defaultdict(list)
    for path in wires:
        ceiling = next(parent for parent in path.parents if parent in ceilings)
        branches[ceiling / path.relative_to(ceiling).parts[0]].append(path)
    return {Path(commonpath(paths)) for paths in branches.values()}


def _shard_groups(spec, base, plan, blocks, common, fleet=BUILTIN_FLEET):
    from .pact_campaign_plan import requested_formats
    stage = spec["stage"]
    planned = "stage1_planning" in spec
    require(not planned or (stage == "stage1" and "layers_per_shard" not in spec),
            "stage1_planning requires Stage 1 without layers_per_shard")
    layer_width = spec.get("layers_per_shard")
    bundled = planned or "layers_per_shard" in spec
    prefix = "wire" if stage == "wire-shard" else "b2"
    if bundled and not planned:
        require(type(layer_width) is int and layer_width >= 1, "invalid layers_per_shard")
    width = spec["experts_per_shard"]
    require(type(width) is int and width >= 1, "invalid experts_per_shard")
    tail = spec.get("tail_experts_per_shard", width)
    require(type(tail) is int and 1 <= tail <= width, "invalid tail_experts_per_shard")
    shards = []
    sparse = spec.get("unit_formats", common.get("unit_formats"))
    wire_formats = spec.get("wire_formats", common.get("wire_formats"))
    if stage == "wire-shard" and wire_formats is not None:
        sparse = wire_formats
    if stage == "stage1" and sparse == {} and wire_formats:
        return
    if sparse is not None:
        require(isinstance(sparse, dict) and sparse and sparse.keys() <= {u for b in blocks for u in b["members"]},
                "unknown sparse job members")
    for b in blocks:
        members = b["members"]
        sizes = [len(list(items)) for _, items in groupby(members, lambda n: plan["expert_units"][n]["expert"])
                 ] if b["module"] in plan["stacks"] else [len(members)]
        start = offset = 0
        while offset < len(sizes):
            step = tail if len(sizes) - offset <= width else width
            end = start + sum(sizes[offset:offset+step])
            offset += step
            shard = dict(block=b["module"], start=start, end=end)
            if sparse is not None:
                subset = {n: sparse[n] for n in members[start:end] if n in sparse}
                if not subset:
                    start = end
                    continue
                shard["unit_formats"] = requested_formats(b, members[start:end], subset)
            suffix = shard_suffix(shard)
            if not bundled or (stage == "wire-shard" and sparse is None and b["module"] in plan["stacks"]):
                yield f"{prefix}-{suffix}", shard, None
            else:
                shards.append((b, shard))
            start = end
    if planned:
        for name, bundle, span in _planned_bundles(spec, base, shards, plan, fleet):
            yield name, dict(shards=bundle), span
    elif bundled:
        for name, bundle in _layer_bundles(shards, layer_width, plan, prefix):
            yield name, dict(shards=bundle), None


def wire_hosts(fleet, platforms, plan=None, spec=None, base=Path("/")):
    """The measured encode hosts of each producer platform. A new host must match the shard's own image and kernel."""
    return {p: [h.envelope("encode") for h in fleet.admitted("encode", platform=p, **(
        {} if fleet is BUILTIN_FLEET else host_needs(plan, spec, "wire-shard", p, base=base)))] for p in platforms}


#: The generation 1 wire hosts. The logical wire rows depend on these alone.
WIRE_HOSTS = wire_hosts(BUILTIN_FLEET, WIRE_PLACEMENT)


def _wire_estimate(inputs, blocks, shapes, recipes):
    work = count = peak = 0
    complete = True
    for sub in inputs.get("shards", [inputs]):
        block = blocks[sub["block"]]
        selected = sub.get("unit_formats")
        if selected is None:
            menu = [fmt for _, fmt in block.get("candidate_formats", ())]
            selected = dict.fromkeys(block["members"][sub["start"]:sub["end"]], menu)
        for name, formats in selected.items():
            n = max(1, len({recipes.get(fmt, fmt) for fmt in formats}))
            count += n
            if name not in shapes:
                complete = False
                continue
            rows, cols = shapes[name]
            work += rows * cols * n
            # Tessera #2964/#3067 encoder workspace plus Hessian and LDL planes.
            peak = max(peak, 36 * rows * cols + 16 * cols * cols)
    return work if complete else None, max(1, count), peak


def _wire_fits(hosts, work, peak, scheduled):
    return tuple(h.name for h in hosts if h.admits(peak, 0) and (not scheduled or work is not None or h.uma))


def _wire_platforms(groups, platforms, plan, blocks, speeds, scheduled, hosts=WIRE_HOSTS):
    shaped = all("rows" in u and "cols" in u for u in plan.get("expert_units", {}).values())
    shapes = wire_unit_shapes(plan) if shaped else {}
    recipes = {fmt: (entry["grid"], entry["q256"], entry.get("scale_group_k", plan.get("scale_group_k") if entry["grid"] == "E2M1x2" else None))
               for fmt, entry in plan.get("format_entries", {}).items()}
    capacity = {p: sum((h.relative_speed(speeds) for h in hosts[p]), 0.0) for p in platforms}
    for p, cap in capacity.items():
        require(isfinite(cap) and cap > 0, f"invalid wire speed capacity for {p}")
    estimates = [_wire_estimate(inputs, blocks, shapes, recipes) for _, inputs, _ in groups]
    # Use one work unit across the roster when shape metadata is incomplete.
    complete = all(work is not None for work, _, _ in estimates)
    pending = []
    for i, (work, count, peak) in enumerate(estimates):
        eligible = {p: _wire_fits(hosts[p], work, peak, scheduled) for p in platforms}
        eligible = {p: names for p, names in eligible.items() if names}
        require(eligible or not platforms, f"{groups[i][0]}: estimated wire peak VRAM ({peak} bytes) exceeds all "
                f"configured wire producers ({', '.join(platforms)})")
        pending.append((len(eligible), -(work if complete else count), i, eligible))
    # Standalone job files need a platform now. The DAG can wait for a free host.
    assigned, load = {}, Counter()
    for _, negative_cost, i, eligible in sorted(pending):
        cost = -negative_cost
        platform = None
        if eligible and not scheduled:
            platform = min(eligible, key=lambda p: ((load[p] + cost) / capacity[p], load[p] / capacity[p], p))
            load[platform] += cost
        # Generation 1 alone decides the logical row, so an appended host never changes a node key.
        first = [h for p in platforms for h in _wire_fits(WIRE_HOSTS.get(p, ()), *estimates[i][::2], scheduled)]
        assigned[i] = platform, estimates[i][2], cost, eligible, first
    return assigned


def _place_shard(row, platform, host=None, moe_peak=None, hosts=WIRE_HOSTS):
    require(platform in WIRE_PLACEMENT or host is not None, f"{row['name']}: a {platform} producer needs a chosen host")
    placement = WIRE_PLACEMENT.get(platform, dict(placement_reason=f"this shard requires a qualified {platform} host"))
    inputs = dict(row["inputs"])
    if host is not None:
        placement = placement | dict(placement=f"host:{host}", allowed_hosts=[host],
                                     flux_submit_args=[f"--requires=host:{host}"])
    if moe_peak is not None:
        discrete = [h.device_bytes for h in hosts[platform] if not h.uma and host in (None, h.name)]
        if discrete:
            require(moe_peak > 0, f"{row['name']}: missing wire peak for a discrete producer")
            inputs["moe_batch_cap"] = max(1, min(discrete) * 55 // (100 * moe_peak))
        else:
            inputs.pop("moe_batch_cap", None)
    return dict(row, inputs=inputs, platform=platform, placement=placement)


def wire_dispatch(eligible, moe_peak, hosts=WIRE_HOSTS):
    platforms = {host: p for p, hosts in eligible.items() for host in hosts}

    def bind(request, chosen):
        host, = chosen
        require(host in platforms, "unadmitted wire host")
        spec = request["spec"]
        # A row that generation 1 placed already names this host, so its attempt keeps the logical request.
        if "platform" not in spec["row"] or host not in spec["row"]["placement"]["allowed_hosts"]:
            spec["row"] = _place_shard(spec["row"], platforms[host], host, moe_peak, hosts)
        return request

    return bind


def shard_rows(spec, base, plan, topology, *, scheduled=False, fleet=BUILTIN_FLEET):
    """Plan the same row names and bounds before any wire files exist.

    The ``eligible`` and ``moe_peak`` of a scheduled row are scheduling data for ``fleet``. The caller removes them. The rest
    is the logical row: its bytes depend on the plan and on generation 1, and never on an appended host.
    """
    common = spec["measurement"] | {k: spec[k] for k in ("plan_inputs", "topology", "refinement_domain") if k in spec}
    wire = spec["stage"] == "wire-shard"
    if not wire and spec["stage"] == "stage1":
        stage1_sequence_batch(plan, common)
        require(type(common.get("decode_always_a16", False)) is bool, "invalid Stage 1 decode_always_a16")
    platforms = sorted((plan.get("environment") or {}).get("producers", {})) if wire else []
    if "producer_platforms" in spec:
        requested = spec["producer_platforms"]
        require(isinstance(requested, list) and requested and len(set(requested)) == len(requested)
                and set(requested) <= set(platforms), "invalid or unpinned producer_platforms")
        platforms = sorted(requested)
    speeds = spec.get("wire_speeds", {})
    # A plan without producers runs its serving image on AArch64. An extended fleet must match each host against it.
    producers = platforms or (["aarch64-cuda"] if wire and fleet is not BUILTIN_FLEET else [])
    hosts = wire_hosts(fleet, producers, plan, spec, base)
    require(isinstance(speeds, dict) and speeds.keys() <= {h.name for p in platforms for h in hosts[p]},
            "wire_speeds must name eligible hosts")
    blocks = refinement_blocks(plan, topology, common, base)
    groups = list(_shard_groups(spec, base, plan, blocks, common, fleet))
    if any(not h.uma for p in producers for h in hosts[p]):
        experts = plan.get("expert_units", {})
        for name in (u for b in blocks if b["module"] in plan["stacks"] for u in b["members"]):
            unit = experts.get(name, {})
            require(all(type(unit.get(k)) is int and unit[k] > 0 for k in ("rows", "cols")),
                    f"missing or invalid wire shape for {name}")
    assigned = {}
    if wire and (scheduled or platforms):
        assigned = _wire_platforms(groups, producers, plan, _block_index(blocks), speeds, scheduled, hosts)
    for i, (name, inputs, span) in enumerate(groups):
        row = dict(name=name, inputs=inputs)
        parts = inputs.get("shards", [inputs])
        platform, peak, cost, eligible, first = assigned.get(i, (None, 0, 0, {}, []))
        if scheduled:
            if span:
                row["duration"] = max(1, ceil(span.cost_s))
            else:
                row["work"] = cost or sum(len(s.get("unit_formats", ())) or s["end"] - s["start"] for s in parts)
        moe_peak = peak if producers and any(s["block"] in plan["stacks"] for s in parts) else None
        if scheduled and eligible:
            single = producers[0] if len(producers) == 1 else None
            if first == WIRE_PLACEMENT.get(single, {}).get("allowed_hosts"):
                row = _place_shard(row, single, None, moe_peak)
            else:
                row["placement"] = dict(placement="gpu", allowed_hosts=first)
            # An extended fleet always states the hosts that fit: the role alone also names an added host that is too small.
            if fleet is not BUILTIN_FLEET or [h for names in eligible.values() for h in names] != first or "platform" not in row:
                row.update(eligible=eligible, moe_peak=moe_peak)
            yield row
            continue
        platform = platform or (fleet.host(span.host).platform if span else "aarch64-cuda")
        yield _place_shard(row, platform, span.host if span else None, moe_peak, hosts)


def teacher_mode(arm, measurement, plan):
    """Resolve the mode in worker order. A plan mode is fixed."""
    mode = next((d["teacher_reference_mode"] for d in (arm, measurement, plan) if "teacher_reference_mode" in d),
                TEACHER_REFERENCE_MODES[0])
    require(mode in TEACHER_REFERENCE_MODES and plan.get("teacher_reference_mode", mode) == mode,
            "invalid or conflicting teacher reference mode")
    return mode


def is_streamed_teacher(arm, measurement, plan):
    return arm.get("kind") == "teacher" and teacher_mode(arm, measurement, plan) == TEACHER_REFERENCE_MODES[1]


def distributed_options(config, ep, *, degree=None, launch=False):
    """The recipe owns fabric settings. Only the admitted worker supplies rank geometry."""
    def clean(value):
        return isinstance(value, str) and value.isprintable() and re.fullmatch(r"\S+", value)

    options = {"master_addr", "master_port", "env", "rdma_devices"}
    degree = ep if degree is None else degree
    derived = {"nodes", "world_size", "ep_size", "rank", "local_rank", "hosts"} if launch else set()
    require(type(degree) is int and degree > 1 and type(ep) is int and ep > 0 and degree % ep == 0
            and isinstance(config, dict) and derived <= config.keys() <= options | derived,
            "invalid distributed serving declaration")
    if launch:
        hosts = config["hosts"]
        require(all(type(config[k]) is int for k in derived - {"hosts"})
                and config["nodes"] == config["world_size"] == degree and config["ep_size"] == ep
                and 0 <= config["rank"] < degree and config["local_rank"] == 0
                and isinstance(hosts, (list, tuple)) and all(map(clean, hosts))
                and len(set(hosts)) == len(hosts) == degree and {"master_addr", "master_port"} <= config.keys(),
                "distributed ranks differ from plan")
    port = config.get("master_port", 29500)
    require(type(port) is int and 1024 <= port <= 65535 and ("master_addr" not in config or clean(config["master_addr"])),
            "invalid distributed rendezvous")
    env = config.get("env", {})
    require(isinstance(env, dict) and env.keys() <= {
        "NCCL_IB_DISABLE", "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "GLOO_SOCKET_IFNAME", "UCX_NET_DEVICES"
    } and all(map(clean, env.values())), "invalid distributed environment")
    devices = config.get("rdma_devices", [])
    ib = Path("/dev/infiniband")
    require(isinstance(devices, list) and all(canonical_absolute(d) and (Path(d) == ib or Path(d).parent == ib)
                                              for d in devices), "invalid distributed RDMA devices")
    return dict(config, master_port=port)


def jobs(spec, base, output, published, *, shard_row=None, stage2_arm=None, host_python="python3", distributed=None):
    stage = spec["stage"]
    if stage2_arm is not None:
        require(stage == "stage2" and "arms" not in spec, "expected one planned Stage 2 arm")
        spec = spec | {"arms": dict([stage2_arm])}
    capture_only = stage in ("capture-routes", "capture-hessians", "capture-mtp-hessians")
    capture = stage in PACT_CAPTURE_STAGES
    serving = stage in PACT_SERVING_STAGES
    require(distributed is None or serving, "distributed launch requires a serving stage")
    hosts = 1
    root = Path(spec["work_dir"])
    require(root.is_absolute(), "work_dir must be absolute")
    planned = "stage1_planning" in spec
    require(not planned or stage == "stage1" and "layers_per_shard" not in spec,
            "stage1_planning requires Stage 1 without layers_per_shard")
    bundled = planned or stage in ("stage1", "wire-shard") and "layers_per_shard" in spec
    # Scratch placement belongs to the launch. It does not change the measurement identity.
    tiers = spec.get("scratch_tiers")
    require(tiers is None or stage in ("capture-hessians", "stage1") and isinstance(tiers, list) and tiers
            and all(isinstance(tier, dict) and Path(str(tier.get("path"))).is_absolute() for tier in tiers),
            "invalid scratch_tiers")
    prefix = "wire" if stage == "wire-shard" else "b2"
    if bundled:
        require(not spec["measurement"].keys() & {"block", "start", "end", "wire_shard", "shards"},
                f"bundled {stage} has single shard fields")
        root = root.resolve()
    bundle_root = root / f"{prefix}-bundles"
    require(not bundled or not bundle_root.is_symlink(), "bundle output directory must not be a symlink")
    def job_row(name, job, results=root, placement=SPARK_PLACEMENT, **resources):
        return dict(name=name, spec=job, hosts=hosts, **placement, **resources,
                    argv=["python3", "-m", PACT_MODULE, stage, str(published/job["path"]), str(results/name)])
    if stage in ("solve", "select"):
        pinned = job_pins(spec["measurement"], base)
        job = write(output, f"{stage}.json", codec.encoded(pinned))
        if stage == "select":
            write(output, "jobs.json", codec.encoded([job_row(stage, job, gpus=0)]))
            return
        # One CPU job per case, each solving the spec narrowed to that case; join-solve then writes the
        # summary in the declared case order (#5819).
        require(isinstance(pinned.get("cases"), dict) and pinned["cases"], "specify solve cases")
        # Case specs and case results live in separate directories, so no two case labels collide
        # even when work_dir is this jobs directory (``alpha`` against ``alpha.json``).
        results = root / "solve-results"
        names = [campaign_label(name) for name in pinned["cases"]]
        write(output, "join-solve.json", codec.encoded(
            {"solve": job, "case_results": {name: str(results / f"solve-{name}") for name in names}}))
        write(output, "jobs.json", codec.encoded([
            job_row(f"solve-{name}", write(output, f"solve-specs/{name}.json", codec.encoded(pinned | {"cases": {name: case}})),
                    results=results, gpus=0) for name, case in pinned["cases"].items()]))
        return
    require(capture or serving or stage in PACT_PRODUCER_STAGES, f"unknown measurement stage {stage}")
    from .flux_jobs import _source_identity
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, require_exact_tessera_runtime_pin
    source = _source_identity(Path(__file__).resolve().parents[1])
    checkout = dict(source=source["checkout"], target="/workspace", readonly=True, commit=source["commit"])
    plan = read_pin(base, spec["plan_inputs"])
    ep = plan.get("expert_parallel", 1)
    if serving and (ep > 1 or distributed is not None):
        hosts = world_size(plan)
        require(ep == 1 or plan.get("stacks"), "distributed EP requires a routed stack")
    if distributed is not None:
        distributed = distributed_options(distributed, ep, degree=hosts, launch=True)
    topology = read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "job topology differs")
    contract = None
    tessera_pin = load_tessera_serving_runtime_pin()
    require_exact_tessera_runtime_pin(tessera_pin, installed_contract_sha256=tessera_pin.contract_sha256)
    tessera_mount = pact_tessera_mount(stage, tessera_pin.producer_commit, tessera_pin.contract_sha256)
    # Only export-arm, Stage 2 and Stage 4 can serve an audited upgrade of the plan image (#6184). The audit reads
    # the contract of the provisioned tree, and not the contract of the Tessera that this process installs.
    upgrade = serving or stage == "export-arm"
    if upgrade:
        source = Path(tessera_mount["source"])
        contract = pinned_campaign_contract((source if serving else source / "tessera/serving/runtime_contract.json").read_bytes())
    environment = plan.get("environment")
    pins = read_pin(base, spec["environment"]) if "environment" in spec else environment
    producers = wire_producer_images(environment, pins)
    producer_platforms = stage == "wire-shard" and producers
    if environment is not None:
        for lane in (("capture",) if capture_only else ("capture", "serving")):
            require(lane_bound(plan, pins, lane, upgrade=upgrade, contract=contract), "different campaign environment")
            if lane == "capture":
                require(pins[lane].get("built_extensions") is None,
                        "built_extensions is only supported for serving stages (stage2, stage4)")
            require(re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", pins[lane]["image"] or ""),
                    f"missing {lane} image digest")
        if not (capture_only or serving):
            require_plan_serving_image(plan, pins["serving"]["image"], contract=contract)
        image = effective_image(plan, spec, stage, base=base)
        require(spec.get("image", image) == image, "job override differs from campaign image")
    else:
        image = spec["image"]
        require(re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image), "pin the measurement image by digest")
    built_mount = None
    cached_producer = spec.get("cached_producer_commit")  # a declared commit is a full Git SHA, never null
    require("cached_producer_commit" not in spec or stage == "export-arm", "cached_producer_commit is only supported for export-arm")
    built_extensions = spec.get("built_extensions")
    env_built = pins["serving"].get("built_extensions") if environment is not None and serving else None
    if built_extensions is not None and env_built is not None:
        require(built_extensions == env_built, "job built_extensions differs from campaign environment")
    built_extensions = built_extensions if built_extensions is not None else env_built
    if built_extensions is not None:
        require(serving, "built_extensions is only supported for serving stages (stage2, stage4)")
        require(isinstance(built_extensions, dict) and set(built_extensions) == {"path", "build_json_sha256"},
                "built_extensions must declare path and build_json_sha256 only")
    # The Tessera that wrote the cached units verifies them, and the pinned Tessera exports them (#6184).
    cached_mount = ("cached_producer_commit" in spec or None) and pact_cached_producer_mount(cached_producer, tessera_pin.producer_commit)
    if serving:
        cells = require_plan_serving_image(plan, image, contract=contract)
        cell_commit, cell_source = serving_cell_code(cells)
        if built_extensions is not None:
            required_names = frozenset(
                row["module_name_prefix"]
                for row in contract["native_extensions"]
                if not row["module_name_prefix"].endswith("_")
            )
            platforms = {cell.get("platform") for cell in cells}
            require(len(platforms) == 1 and isinstance(next(iter(platforms)), str),
                    "qualified cells disagree on target platform_token")
            cell_torches = {cell.get("runtime", {}).get("torch") for cell in cells if cell.get("runtime", {}).get("torch")}
            expected_pkgs = dict(pins["serving"].get("packages", {})) if environment is not None else {}
            if len(cell_torches) == 1:
                expected_pkgs.setdefault("torch", next(iter(cell_torches)))
            built_mount = pact_built_extensions_mount(
                stage, built_extensions["path"], built_extensions["build_json_sha256"],
                image_digest=image.rpartition("@")[2],
                contract_sha256=tessera_pin.contract_sha256,
                tessera_commit=cell_commit or tessera_pin.commit,
                serving_source_sha256=cell_source,
                platform_token=next(iter(platforms)),
                packages=expected_pkgs,
                required_names=required_names,
            )
    common = {k: dict(spec[k], path=str(pin(base, spec[k]).path.resolve()))
              for k in ("plan_inputs", "topology", "refinement_domain") if k in spec}
    require(not (common.keys() | {"producer_platform", "image", "environment", "built_extensions", "cached_producer_commit"}) & spec["measurement"].keys(),
            "measurement overrides campaign or topology pins")
    common.update(spec["measurement"], image=image)
    if stage == "stage1":
        stage1_sequence_batch(plan, common)
        require(type(common.get("decode_always_a16", False)) is bool, "invalid Stage 1 decode_always_a16")
    if stage in ("wire-shard", "wire-mtp", "wire-embedding"):
        common.update(wire_scale_policy(plan, spec, common))
        if (damping := wire_damping_policy(plan, spec, common)) and stage != "wire-embedding":
            common["ldlq_sigma"] = damping
        window = wire_window_policy(plan, spec, common)
        for key in WINDOW_POLICY_KEYS:
            common.pop(key, None)
        if stage != "wire-embedding":
            common.update(window)
    if "refinement_domain" in common:
        require(all(arm.get("refinement_domain", common["refinement_domain"])["sha256"] == common["refinement_domain"]["sha256"]
                    for arm in spec.get("arms", {}).values()), "arm overrides refinement domain")
    if environment is not None:
        common["environment"] = pins
    if built_extensions is not None:
        common["built_extensions"] = built_extensions
    if cached_producer is not None:
        common["cached_producer_commit"] = cached_producer
    admitted = admitted_host(plan, spec, stage, base=base, platform=shard_row and shard_row.get("platform"))
    own_platform, own_placement = "aarch64-cuda", SPARK_PLACEMENT
    if admitted:
        own_platform = admitted.platform
        own_placement = _place_shard(dict(name=stage, inputs={}), own_platform, admitted.host)["placement"]
    rows = []
    embedding = stage == "wire-embedding"
    require(not embedding or plan.get("embedding"), "wire-embedding requires embedding in plan_inputs")
    device = common.get("device", "cuda" if embedding else "cpu")
    require(device in ("cpu", "cuda"), "device must be cpu or cuda")

    def host_row(name, fields):
        if stage in PACT_HOST_STAGES and device == "cpu":
            if plan["shared_files"] and (not embedding or "body_source" in fields):
                require_body_view(fields, base)
            row = job_row(name, write(output, f"{name}.json", codec.encoded(job_pins(fields, base))),
                          placement=X86_PLACEMENT, gpus=0)
            # Isolated startup: no inherited PYTHONPATH or user site before the launcher checks the tree.
            launcher = str(Path(checkout["source"]) / "tools/pact_host_stage.py")
            return row | dict(argv=[host_python, "-I", "-B", launcher, *row["argv"][3:]])

    catalogs, verified_routes = {}, {}
    protected = (*PACT_PROTECTED_TARGETS, SPARK_HOST_FILE.parent, Path(checkout["source"]))

    def catalog_wires(ref):
        """The directories of the cached wires and input scales that a catalog pin names. One read per catalog."""
        if ref["sha256"] not in catalogs:
            catalog = read_pin(base, ref)
            dirs = {Path(row["rel_path"]).parent for units in catalog["catalog"].values()
                    for record in units.values() for row in wire_roles(record)}
            if scales := catalog["input_scales"]:  # export_arm reads the input scales that the catalog pins
                dirs.add(pin(base, scales).path.resolve().parent)
            require(all(path.is_absolute() for path in dirs), "catalog wire paths must be absolute")
            catalogs[ref["sha256"]] = dirs
        return catalogs[ref["sha256"]]

    def add(name, inputs, ranks, *, platform=own_platform, placement=own_placement):
        if serving:
            world_size(plan, common, inputs)
        require(not inputs.keys() & {"producer_platform", "image", "environment", "plan_inputs", "topology", "device", "cached_producer_commit"}, "arm overrides campaign identity")
        directories = {published.resolve()}
        fields = common | inputs
        if "embedding_wire" in fields:
            require(stage in ("stage1", "export-arm") and plan.get("embedding"), "embedding_wire requires a planned embedding")
        if stage == "stage1" and "formats" in plan.get("embedding", {}):
            primary = [s for s in inputs.get("shards", [inputs]) if owns_lookup(topology, s)]
            if primary:
                # An incremental join already holds the lookup from the original draw.
                require("embedding_wire" in fields or "unit_formats" in primary[0] or not plan["embedding"]["entries"],
                        "Stage 1 requires the embedding wire pin")
            else:
                fields.pop("embedding_wire", None)
        if host := host_row(name, fields):
            rows.append(host)
            return
        if capture or serving:
            expected = expected_numeric_class(plan, spec, common, inputs, lane="capture" if capture else "serving")
            if expected is not None:
                require(image.endswith("@" + expected.image_digest), "numeric_class differs from the job image")
                fields["expected_numeric_class"] = expected.to_dict()
        if producer_platforms:
            fields.update(producer_platform=platform, image=producers[platform])
        row_image = fields["image"]
        # The launch runs exactly the image and the architecture that admitted this host.
        require(admitted is None or platform == admitted.platform and row_image == effective_image(
            plan, spec, stage, platform, base=base) == admitted.qualifications[HOST_ROLE[stage]].image,
            f"{name}: the launch differs from the qualification of its host")
        wires = set()
        shards = fields.pop("shards") if bundled and "shards" in inputs else None
        results = bundle_root if shards is not None else root
        payload = job_pins(fields, base, directories=directories)
        if shards is not None:
            payload["shards"] = job_pins(shards, base, directories=wires)
        if stage == "stage1" and "early_stop_bounds" in payload:
            bounds = payload["early_stop_bounds"]
            require(isinstance(bounds, dict), "early_stop_bounds must be an object")
            selected = {}
            for part in shards or [inputs]:
                if "unit_formats" in part:
                    for n, menu in part["unit_formats"].items():
                        if n in bounds:
                            selected[n] = {f: bounds[n][f] for f in menu if f in bounds[n]}
                else:
                    members = score_members.get(part["block"], ())[part["start"]:part["end"]]
                    selected.update((n, bounds[n]) for n in members if n in bounds)
            payload["early_stop_bounds"] = selected
        mounts = {}
        def mount(source, target, readonly=True):
            mounts[str(target)] = dict(source=str(source), target=str(target), readonly=readonly)
        traces = trace_pins(payload)
        if capture or stage in ("wire-shard", "wire-mtp") or (serving and (traces or payload.get("kind") == "teacher")):
            source = Path(plan["model"]).resolve(strict=True)
            mount(source, source)
        if (capture or serving) and plan["shared_files"]:
            replica, = {Path(row["source"]).parent for row in plan["shared_files"]["files"].values()}
            mount(replica, replica)

        def mount_view(key, blocked=()):
            path = canonical_absolute(payload.get(key))
            require(path and "," not in path, "checkpoint mount target must be canonical and absolute")
            target = Path(path)
            require(not any(mount_paths_overlap(target, other) for other in blocked),
                    "checkpoint mount target overlaps a protected or mounted path")
            view = payload.get("checkpoint_mounts")
            require(isinstance(view, dict), "missing checkpoint mounts")
            source_dir = pin(base, view).path.parent
            table = read_pin(base, view)
            require(INDEX in table and "config.json" in table, "incomplete checkpoint mounts")
            for filename, entry in table.items():
                require(filename not in ("", "..") and Path(filename).name == filename and entry["read_only"] is True,
                        "invalid checkpoint mount")
                source = (source_dir / entry["source"]).resolve(strict=True)
                require(not serving or not mount_paths_overlap(target, source.parent),
                        "checkpoint mount target overlaps a source directory")
                mount(source, target / filename)

        if stage in PACT_HOST_STAGES and plan["shared_files"] and (not embedding or "body_source" in payload):
            mount_view("body_source")
        elif stage in PACT_HOST_STAGES or serving and not plan["shared_files"]:
            model = payload.get("body_source", plan["model"]) if embedding else plan["model"]
            target = Path(payload["checkpoint"] if serving else model).resolve(strict=True)
            mount(target, target)
        if serving and not traces and payload.get("kind") != "teacher":
            config = Path(plan["model"]) / "config.json"
            mount(config.resolve(strict=True), config)
        mount("/etc/hostname", SPARK_HOST_FILE)
        if admitted:  # The container repeats the host check for this one role and this one document.
            ref = spec["host_eligibility"]
            mount(pin(base, ref).path.resolve(), host_eligibility_file(HOST_ROLE[stage], ref["sha256"]))
        from tessera import native_wire

        arch = platform.partition("-")[0]
        rust = fleet_root(arch)
        mount(rust, rust)
        for tier in tiers or ():
            mount(tier["path"], tier["path"], readonly=False)
        writable = {results}
        if "source_digest_cache" in payload:
            writable.add(Path(payload["source_digest_cache"]))
        writable_paths = writable | {Path(t["path"]) for t in tiers or ()}
        writable_paths |= {path.resolve() for path in writable_paths}
        pinned = [lib for lib in tessera_pin.serving_native_libraries
                  if lib.name == native_wire.MEMFD_NAME and arch in lib.sha256]
        if pinned or arch in native_wire.PINNED:
            wire = native_wire.PINNED.get(arch)
            require(isinstance(wire, tuple) and len(wire) == 2
                    and all(isinstance(value, str) and value for value in wire),
                    f"missing or invalid Tessera native wire pin for {arch}")
            library, digest = wire
            require(any(lib.abi_version == native_wire.ABI_VERSION and lib.sha256[arch] == digest for lib in pinned),
                    "Tessera native wire library differs from the runtime pin")
            wire_dir = Path(library).parent
            require(wire_dir.is_absolute(), "Tessera native wire directory must be absolute")
            wire_paths = (wire_dir, wire_dir.resolve())
            require(not any(mount_paths_overlap(path, candidate) for path in writable_paths for candidate in wire_paths),
                    "writable campaign directory overlaps the Tessera native wire library")
            mount(wire_dir, wire_dir)
        if "route_capture" in payload and stage in ("capture-hessians", "capture-mtp-hessians", "stage1", "stage2"):
            prior = route_capture_input_dirs(plan, payload, base, verified=verified_routes)
            blocked = {*protected, *writable_paths, root, root.resolve()}
            require(not any(mount_paths_overlap(path, target) for path in prior for target in blocked),
                    "route capture overlaps a writable, protected or work directory")
            for path in sorted(prior):
                mount(path, path)
        if "embedding_wire" in payload:
            directory = Path(payload["embedding_wire"]["path"]).parent
            require(not any(path.resolve().is_relative_to(directory) for path in writable),
                    "embedding wire requires a separate read-only input directory")
            # For export, catalog_wires and job_pins already cover this read-only directory.
            if stage == "stage1":
                mount(directory, directory)
        if shards is not None:
            mount(root, root)
            external = {path for path in wires if not path.is_relative_to(root)}
            require(not any(mount_paths_overlap(path, target) for path in wires for target in writable_paths)
                    and not any(root.is_relative_to(path) for path in external),
                    "wire shard overlaps a writable directory or the work directory")
            require(not any(mount_paths_overlap(path, target) for path in wires for target in protected),
                    "wire shard overlaps a protected directory")
            roots = _wire_mount_roots(external, {*protected, *writable_paths, root})
            directories = roots | {path for path in directories
                                   if not any(path.is_relative_to(parent) for parent in roots)
                                   and (not path.is_relative_to(root)
                                        or any(path.is_relative_to(directory) for directory in writable))}
        if stage == "export-arm" or "prior_catalog" in fields:
            # Both consumers read cached wires at the paths in the joined catalog.
            blocked = {*protected, *writable_paths, *map(Path, mounts)}
            wires = catalog_wires(fields["catalog"] if stage == "export-arm" else fields["prior_catalog"])
            require(not any(mount_paths_overlap(path, other) for path in wires for other in blocked),
                    "cached wire directory overlaps a writable, protected or mounted directory")
            roots = _wire_mount_roots(wires, blocked)
            directories = roots | {path for path in directories if not any(path.is_relative_to(r) for r in roots)}
        for path in sorted(directories - {root}):
            if str(path) not in mounts:
                mount(path, path)
        if serving and plan["shared_files"]:
            mount_view("checkpoint", (*protected, *writable_paths, Path(plan["model"]), *map(Path, mounts)))
        for path in sorted(writable):
            require(path.is_absolute() and str(path) not in mounts
                    and not Path(checkout["source"]).is_relative_to(path.resolve())
                    and not path.resolve().is_relative_to(checkout["source"]),
                    "writable campaign directory overlaps an input or checkout")
            path.mkdir(parents=True, exist_ok=True)
            mount(path, path, readonly=False)
        for checked in filter(None, (tessera_mount, built_mount, cached_mount)):
            require(checked["target"] not in mounts, "campaign data overlaps a Tessera mount")
            mounts[checked["target"]] = checked
        launch = dict(
            pact_stage=stage,
            container=dict(image=row_image, mounts=list(mounts.values())),
            checkout_mount=checkout,
            env=pact_container_environment(stage, row_image, tiers and codec.text(tiers), cached_producer=cached_producer,
                                           built_extensions=built_mount is not None),
        )
        if producer_platforms:
            launch["producer_platform"] = platform
        if cached_mount:
            launch["tessera_cached_producer"] = cached_producer
        if built_mount:
            launch["tessera_built"] = dict(
                path=built_mount["source"],
                build_json_sha256=built_extensions["build_json_sha256"],
            )
        if distributed is not None:
            launch["distributed"] = dict(distributed)
        launch_arg = codec.text(launch)
        require_unwritable_rust_engines(launch["container"]["mounts"], Path(checkout["source"]))
        if distributed is not None or shards is not None or tiers or built_mount is not None or stage in PACT_HOST_STAGES:
            validate_container(launch)
            validate_pact_mounts(launch, stage, launch["container"]["mounts"], Path(checkout["source"]))
            # Linux allows 32 pages per argument, including the terminator. Use 4 KiB pages.
            require(len(launch_arg) < 128 * 1024,
                    f"{stage} mounts exceed the Linux argument limit ({len(launch_arg) + 1} bytes). "
                    "Use fewer layers per shard or move the wires to a safe shared directory.")
        job = write(output, f"{name}.json", codec.encoded(payload))
        row = job_row(name, job, results, placement=placement, image=row_image, tensor_parallel=ranks)
        if stage == "stage4" and is_streamed_teacher(inputs, common, plan):
            require(distributed is None, "a streamed teacher cannot use distributed serving")
            row.update(hosts=1, tensor_parallel=1)
        elif serving and "expert_parallel" in plan:
            row["expert_parallel"] = plan["expert_parallel"]
        if producer_platforms:
            row["gpus"] = 1
        if stage == "stage2":  # This row uses SPARK_PLACEMENT. Each GB10 L3 serves five performance cores.
            row["cores"] = 5
        row["argv"] = [host_python, "-m", "tools.tessera_campaign_container", "--spec", launch_arg, "--", *row["argv"]]
        rows.append(row)
    if capture_only or stage in ("wire-mtp", "wire-embedding"):
        if stage in ("capture-mtp-hessians", "wire-mtp"):
            require(plan.get("mtp_plan"), f"{stage} requires mtp_plan in plan_inputs")
        add(stage, {}, 1)
    elif stage in ("stage1", "wire-shard"):
        score_members = {b["module"]: b["members"] for b in topology["blocks"]}
        common.pop("unit_formats", None)
        common.pop("wire_formats", None)
        bundled_wires = _bundled_wire_pins(root) if stage == "stage1" and shard_row is None else {}
        for row in [shard_row] if shard_row is not None else shard_rows(spec, base, plan, topology):
            inputs = row["inputs"]
            if stage == "stage1":
                for shard in inputs.get("shards", [inputs]):
                    suffix = shard_suffix(shard)
                    directory = root / f"wire-{suffix}"
                    if shard_row is not None:
                        binding = shard["wire_shard"]
                    elif suffix in bundled_wires:
                        require(not directory.exists() and not directory.is_symlink(), "ambiguous bundled wire shard")
                        directory, binding = bundled_wires[suffix]
                    else:
                        binding = campaign_json((directory / "wire-shard.pin.json").read_bytes())
                    recording = read_pin(directory, binding)
                    require(all(recording["inputs"][k] == shard[k] for k in ("block", "start", "end")),
                            "wire shard has different bounds")
                    shard["wire_shard"] = dict(binding, path=str(directory / binding["path"]))
            add(row["name"], inputs, 1, platform=row["platform"], placement=row["placement"])
        if not rows and stage == "stage1" and spec.get("unit_formats", spec["measurement"].get("unit_formats")) == {}:
            write(output, "jobs.json", codec.encoded([]))
            return
    elif serving or stage == "export-arm":
        if stage == "stage2":
            # The campaign DAG sends one arm per worker after it checks the full placement roster.
            placements, orders = _Placements() if stage2_arm is None else None, []
            requests = {name: common | arm for name, arm in spec["arms"].items()}
            for name, request in requests.items():
                result, order = stage2_placement(request, base, topology, read_pin(base, request["assignment"]), name,
                                                 placements=placements)
                if result[0] != "uniform":
                    orders.append(order)
            require(len(set(orders)) <= 1, "submitted mixed arms use different execution orders")
            if placements is not None:
                placements.require_submitted_pairs(len(spec["arms"]))
            _check_stage2_windows(base, common, list(requests.values()))
        for name, arm in spec["arms"].items():
            add(f"{stage}-{campaign_label(name)}", dict(arm=name, **arm), plan["tensor_parallel"] if serving else 1)
    require(rows, "empty measurement job set")
    write(output, "jobs.json", codec.encoded(rows))


def _block_index(blocks):
    index = {b["module"]: b for b in blocks}
    require(len(index) == len(blocks), "duplicate block in the planned roster")
    return index


def _held(read, *args):
    """Read now. Return a call that gives the value, or raises the read's own error where a serial read would."""
    try:
        value = read(*args)
    except Exception as exc:
        return partial(_raise, exc)
    return lambda: value


def _raise(exc):
    raise exc


def held_reads(items, read, *, workers=None):
    """Read ahead at most one window of items. Yield ``(item, take)`` in input order. ``take()`` can refuse.

    Reads wait for storage, so the default overlaps two of them also on one CPU. One worker reads inline.
    """
    workers = max(2, min(8, _digest_verify_workers())) if workers is None else workers
    if workers == 1:
        return ((item, _held(read, item)) for item in items)
    return ordered_io_windows(items, lambda pool, item: pool.submit(_held, read, item).result, workers)


DIGEST_BATCH = 256


@contextmanager
def digest_batches(error_message, *, batch=DIGEST_BATCH):
    """Verify checks in input order, in batches of at most ``batch`` that span formats and shards.

    Every added check settles before the block ends. A refusal in the block first settles the earlier checks, so a
    corrupt file is reported ahead of a later fault, as in a serial join.
    """
    pending = []
    with DigestVerifyPool() as verifier:
        def settle(least=1):
            while len(pending) >= least:
                checks = pending[:batch]
                del pending[:batch]
                try:
                    verifier.verify(checks, error_message=error_message)
                except Exception:
                    pending.clear()  # The first refusal stands. A later check must not replace it.
                    raise

        def add(checks):
            pending.extend(checks)
            settle(batch)

        try:
            yield add
        except Exception:
            settle()
            raise
        settle()


def _join_wire_record(catalog, fmt, unit, record, *, repair):
    copies = physical_wire_copies(catalog, fmt, unit)
    previous = catalog.get(fmt, {}).get(unit)
    incoming = wire_roles(record)
    if previous is not None:
        require([r["identity"] for r in wire_roles(previous)] == [r["identity"] for r in incoming],
                "conflicting Stage 1 wire")
    upgrades = []
    if copies:
        require(len(copies) == len(incoming), "conflicting Stage 1 wire")
        for alternatives, role in zip(copies, incoming, strict=True):
            first = alternatives[0]
            require(physical_role(first) == physical_role(role), "conflicting Stage 1 wire")
            key = role.get("weight_wire_key")
            if key != first.get("weight_wire_key"):
                require((previous is None or repair) and first.get("weight_wire_key") is None
                        and is_sha256hex(key) and isinstance(first.get("identity"), dict) and first["identity"],
                        "conflicting Stage 1 wire")
                upgrades.extend((copy, key) for copy in alternatives)
    for copy, key in upgrades:
        copy["weight_wire_key"] = key
    catalog.setdefault(fmt, {})[unit] = record


def pin_identity(value):
    return value["sha256"] if isinstance(value, dict) and "path" in value and "sha256" in value else value


def draw_field(record, key):
    """One draw field by identity: a pin by digest; the routed Hessian blend by its policy ("default" is 0.10)."""
    return routed_hessian_policy(record).get(key) if key == "moe_hessian_eps" else pin_identity(record.get(key))


def names_field(record, key):
    return key in record or key == "moe_hessian_eps" and "moe_hessian_mode" in record


def wire_catalog_records(spec, base, checks=None):
    """Rebuild the physical index from pinned shard receipts, independently of B2."""
    from .pact_campaign_io import embedding_catalog
    from .pact_campaign_plan import requested_formats

    plan = read_pin(base, spec["plan_inputs"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different wire topology")
    blocks = _block_index(refinement_blocks(plan, read_pin(base, spec["topology"]), spec, base))
    expected = {(unit, fmt) for b in blocks.values() for unit in b["members"] for _, fmt in b["candidate_formats"]}
    catalog, seen = {}, set()

    def merge(root, table):
        for fmt, group in table.items():
            for name, record in group.items():
                for role in catalog_roles(table, fmt, name):
                    file = role["file"]
                    path = root / file
                    require(file not in ("", ".", "..") and Path(file).name == file == role["rel_path"]
                            and not path.is_symlink(), "wire must be local to its shard")
                    if checks is not None:
                        checks.add((path, role["blob_sha256"], role["source_wire_sha256"], role["blob_bytes"]))
                    role["rel_path"] = str(path)
                _join_wire_record(catalog, fmt, name, record, repair=False)

    keys = ("plan_inputs", "topology", "source_files", "calibration", "fit_ids", "hessian_reference",
            "hout_diags", "input_scales", "moe_hessian_eps", "route_capture", "routing_traces", "environment")
    draw = first = None
    with closing(held_reads(spec["shards"].items(), lambda item: read_pin(base, item[1]))) as receipts:
        for (suffix, ref), receipt in receipts:
            shard = receipt()
            inputs = shard["inputs"]
            require(shard_suffix(inputs) == suffix, "wire suffix differs from its receipt")
            wire_scale_policy(plan, spec, inputs)
            wire_damping_policy(plan, spec, inputs)
            wire_window_policy(plan, spec, inputs)
            require_wire_producer_receipt(plan, shard)
            check_wire_origins(plan, shard, expected_wire_producer)
            identity = {k: inputs.get(k) for k in keys} | trace_digests(inputs) | dict(moe_hessian_eps=draw_field(inputs, "moe_hessian_eps"))
            if "numeric_class" in shard:
                identity["numeric_class"] = NumericClass.from_dict(shard["numeric_class"]).to_dict()
            if draw is None:
                require(all(pin_identity(identity[k]) == draw_field(spec, k) for k in keys if names_field(spec, k))
                        and identity["source_files"] and identity["hessian_reference"], "different wire draw or plan")
                draw = identity
                first = inputs
            require(identity == draw, "wire shards used different draws")
            block = blocks[inputs["block"]]
            start, end = inputs["start"], inputs["end"]
            require(0 <= start < end <= len(block["members"]), "invalid wire shard bounds")
            selected = requested_formats(block, block["members"][start:end], inputs.get("unit_formats"))
            cells = {(n, f) for n, menu in selected.items() for f in menu}
            table = shard["catalog"]
            require(cells and seen.isdisjoint(cells) and all(table.values())
                    and cells == {(n, f) for f, group in table.items() for n in group}, "wrong wire shard roster")
            seen.update(cells)
            merge(pin(base, ref).path.resolve().parent, table)
    require(draw and seen == expected, "incomplete wire catalog")
    if "embedding_wire" in spec:
        merge(*embedding_catalog(plan, first | spec, base))
    require_wire_damping(plan, catalog)
    require_wire_window_source(plan, catalog)
    metadata = {k: draw[k] for k in ("plan_inputs", "source_files", "hessian_reference", "input_scales")}
    if draw["hout_diags"] is not None:
        metadata["hout_diags"] = draw["hout_diags"]
    if "numeric_class" in draw:
        metadata["numeric_class"] = draw["numeric_class"]
    return dict(catalog=catalog, **metadata, **recorded_trace_digests(draw))


def join_wire_catalog(spec, base, output):
    checks = set()
    document = wire_catalog_records(spec, base, checks)
    with DigestVerifyPool() as verifier:
        verifier.verify(sorted(checks), error_message="corrupt physical wire")
    write(output, "roster.json", codec.encoded(spec["shards"]))
    write(output, "catalog.json", codec.encoded(document))


def join_stage1(spec, base, output, *, final_output=None):
    topology = read_pin(base, spec["topology"])
    plan = read_pin(base, spec["plan_inputs"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different Stage 1 topology")
    blocks = refinement_blocks(plan, topology, spec, base)
    by_module = _block_index(blocks)
    sensitivity = []
    units = {unit: {f for _, f in b["candidate_formats"]}
             for b in blocks for unit in b["members"]}
    from .pact_campaign_plan import requested_formats
    from .pact_continuous_surface import observation_lower, require_b2_measurement, measurement_protocol, require_one_weight_delta
    from .pact_campaign_io import GATE_ESTIMATOR, role_digest, wire_health

    emb = plan.get("embedding", {})
    lookup = emb.get("owner") if "formats" in emb else None
    if lookup:
        units[lookup] = set(emb["formats"])
    sparse = spec.get("unit_formats")
    wire_refs = spec.get("wire_shards", [])
    previous = spec.get("previous")
    require(not wire_refs or previous and sparse is not None, "wire repair requires an incremental join")
    menus = {n: b.get("qualified_formats", {}).get(n, units[n]) for b in blocks for n in b["members"]}
    if lookup:
        menus[lookup] = units[lookup]
    expected = {(n, f) for n, menu in (units if sparse is None else sparse).items() for f in menu}
    require(expected and (sparse is None or all(n in menus and f in menus[n] for n, f in expected))
            and (sparse is None or all(isinstance(fs, list) and fs and len(fs) == len(set(fs)) for fs in sparse.values())),
            "illegal join roster")
    require(previous is None or sparse is not None, "incremental join requires an explicit sparse roster")
    prior = read_pin(base, previous["catalog"]) if previous else {}
    wire_scale_policy(plan, spec, prior.get("stage1_inputs", {}))
    wire_damping_policy(plan, spec, prior.get("stage1_inputs", {}))
    wire_window_policy(plan, spec, prior.get("stage1_inputs", {}))
    catalog = prior.get("catalog", {})
    fixed = {n for members in plan["fixed_members"].values() for n in members}
    shard_refs = spec.get("shards", [])
    require(shard_refs or wire_refs, "empty Stage 1 join")
    first = read_pin(base, shard_refs[0]) if shard_refs else prior
    draw_inputs = first["inputs"] if shard_refs else prior.get("stage1_inputs", spec)
    def observed(receipt):
        return NumericClass.from_dict(receipt["numeric_class"]) if "numeric_class" in receipt else None
    numeric_class = observed(first)
    if previous:
        prior_class = observed(prior)
        require(prior_class == numeric_class and expected_numeric_class(prior.get("stage1_inputs", {})) == prior_class,
                "prior Stage 1 numeric_class differs")
    historical = numeric_class is None and spec.get("allow_historical_replay") is True
    keys = ("plan_inputs", "calibration", "fit_ids", "route_capture", "routing_traces", "fit_trace", "gate_trace",
            "hout_diags", "moe_hessian_eps", "hessian_reference", "input_scales", "source_files", "k_probes",
            "seed_base", "image", "environment")
    from .pact_campaign_io import read_tensors
    fit = read_tensors(base, draw_inputs["fit_ids"])
    seqs, length = fit["input_ids"].shape
    # A fit file with a completion mask has two B2 scopes. Each is part of the draw: an unmasked draw keeps its digest.
    masked = "completion_mask" in fit
    scope = stage1_token_scope(draw_inputs, masked)
    completion = () if scope == "all" else (int(completion_logit_mask(fit["completion_mask"], (seqs, length)).sum()),)
    require("token_scope" not in spec or stage1_token_scope(spec, masked) == scope, "join token_scope differs from Stage 1 draw")
    default_batch = stage1_sequence_batch(plan, {})
    batch = stage1_sequence_batch(plan, draw_inputs)
    require("sequence_batch" not in spec or stage1_sequence_batch(plan, spec) == batch,
            "join sequence_batch differs from Stage 1 draw")
    decode_always_a16 = stage1_decode_always_a16(draw_inputs, masked)
    require("decode_always_a16" not in spec or stage1_decode_always_a16(spec, masked) == decode_always_a16,
            "join decode_always_a16 differs from Stage 1 draw")
    def draw_identity(inputs, receipt):
        wire_scale_policy(plan, inputs)
        wire_damping_policy(plan, inputs)
        wire_window_policy(plan, inputs)
        require(observed(receipt) == numeric_class, "shards used different Stage 1 numeric_class")
        expected_class = expected_numeric_class(spec, plan, inputs)
        require(expected_class is None or historical or expected_class == numeric_class,
                "missing or conflicting Stage 1 numeric_class")
        require(stage1_token_scope(inputs, masked) == scope, "shards used different Stage 1 token_scope")
        require(stage1_sequence_batch(plan, inputs) == batch, "shards used different Stage 1 sequence_batch")
        require(stage1_decode_always_a16(inputs, masked) == decode_always_a16,
                "shards used different Stage 1 decode_always_a16")
        identity = [draw_field(inputs, k) for k in keys] + ([[scope, *completion]] if masked else [])
        if batch != default_batch:
            identity.append(["sequence_batch", batch])
        if decode_always_a16:
            identity.append(["decode_always_a16", True])
        if numeric_class is not None:
            if "image" in inputs:
                require(isinstance(inputs["image"], str) and inputs["image"].rpartition("@")[2] == numeric_class.image_digest,
                        "Stage 1 numeric_class differs from the draw image")
            identity.append(numeric_class.to_dict())
        return codec.sha256(identity)
    binding = trace_digests(draw_inputs)
    require(all(draw_field(spec, k) == draw_field(draw_inputs, k) for k in keys if names_field(spec, k)),
            "join inputs differ from Stage 1 draw")
    draw = draw_identity(draw_inputs, first)
    requested = trace_digests(spec)
    require(not requested or binding == requested, "Stage 1 trace pair differs from join spec")
    require(draw_inputs["plan_inputs"]["sha256"] == spec["plan_inputs"]["sha256"], "different Stage 1 plan")
    files = read_pin(base, draw_inputs["source_files"])
    weights = next(iter(files.values())) if len(files) == 1 else codec.sha256(files)
    protocol = (seqs, draw_inputs["k_probes"], draw_inputs["seed_base"], length, scope, "rademacher", 1., ["W", "A", "WA"],
                *completion)
    docs, owners, contracts = [], {}, {}
    has_expected_batch = batch != default_batch
    def add_cost(ref, doc):
        require_one_weight_delta(contracts, doc, "B2 shards mix weight-delta precision contracts", gate_estimator=GATE_ESTIMATOR)
        recorded_batch = doc.get("sequence_batch")
        valid_batch = ((type(recorded_batch) is int and recorded_batch == batch)
                       if has_expected_batch else "sequence_batch" not in doc)
        valid_decode_a16 = ((doc.get("decode_always_a16") is True)
                            if decode_always_a16 else "decode_always_a16" not in doc)
        require(measurement_protocol(doc) == protocol and doc["weights_sha256"] == weights
                and doc["routing_traces_sha256"] == pin_identity(draw_inputs.get("routing_traces"))
                and doc["fit_ids_sha256"] == draw_inputs["fit_ids"]["sha256"]
                and doc["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                and valid_batch and valid_decode_a16
                and recorded_trace_digests(doc) == binding, "wrong B2 measurement scope or protocol")
        i = len(docs)
        keep = defaultdict(dict)
        docs.append((ref, doc, keep))
        for n, menu in doc["per_unit"].items():
            for f, row in menu.items():
                if sparse is None:
                    require_b2_measurement(row)
                wire_health(row)
                lower = observation_lower(row)
                require(row.get("total_windows", seqs) == seqs, "wrong partial B2 window count")
                if n == lookup and is_raw_embedding_format(f):
                    require(row["b2"] == 0 and row["wire_sha256"] is None and row["shape"] == emb["shape"],
                            "raw BF16 embedding must have zero B2 and no wire")
                else:
                    require(n not in fixed and n in catalog.get(f, {}), f"{n}/{f}: B2 row without a variable wire")
                    roles = catalog_roles(catalog, f, n)
                    require(row.get("wire_sha256") == role_digest([r["source_wire_sha256"] for r in roles]),
                            f"{n}/{f}: B2 wire differs from catalog")
                key = n, f
                if key in owners:
                    old = docs[owners[key]][2][n][f]
                    if old == row:
                        continue
                    exact = "b2" in row
                    other = "b2" in old
                    old_value = observation_lower(old)
                    fields = ("wire_sha256", "shape", "input_global_scale", "input_scales_sha256", "wire_health")
                    require(all(old.get(k) == row.get(k) for k in fields)
                            and not (exact and other or exact and lower < old_value or other and old_value < lower),
                            "conflicting Stage 1 scores")
                    if not exact and not other:
                        steps = row["completed_windows"] - old["completed_windows"]
                        require(row["total_windows"] == old["total_windows"] and
                                (lower == old_value or steps * (lower - old_value) > 0),
                                "conflicting Stage 1 prefix scores")
                    if other or not exact and lower <= old_value:
                        continue
                    del docs[owners[key]][2][n][f]
                keep[n][f] = row
                owners[key] = i
    if previous:
        require(all(pin_identity(prior.get(k)) == pin_identity(draw_inputs.get(k))
                    for k in ("plan_inputs", "source_files", "hessian_reference", "hout_diags", "input_scales"))
                and recorded_trace_digests(prior) == binding, "prior catalog differs from Stage 1 draw")
        require(prior.get("stage1_draw_sha256", draw) == draw, "shards used different calibration or source")
        legacy_cells = set()
        def authenticate_cache(shard, root):
            require(draw_identity(shard["inputs"], shard) == draw, "legacy shards used different calibration or source")
            for f, group in read_pin(root, shard["cache"])["catalog"].items():
                for n, record in group.items():
                    for role in wire_roles(record):
                        role["rel_path"] = str(root / role["file"])
                    require(catalog.get(f, {}).get(n) == record, "legacy wire differs from shard cache")
                    legacy_cells.add((n, f))
        root = pin(base, previous["sensitivity"]).path.parent
        refs = read_pin(base, previous["sensitivity"])
        if "stage1_draw_sha256" in prior:
            require(prior["sensitivity_shards_sha256"] == sensitivity_shards_digest(refs), "prior join indexes differ")
        with closing(held_reads(refs, lambda ref: read_pin(root, ref))) as prior_docs:
            for ref, prior_doc in prior_docs:
                path = pin(root, ref).path.resolve()
                if "stage1_draw_sha256" not in prior:
                    # Old joined indexes point directly to the original Stage 1 shard.
                    original = read_pin(path.parent, campaign_json((path.parent / "shard.pin.json").read_bytes()))
                    require(original["sensitivity"]["sha256"] == ref["sha256"], "legacy Stage 1 shard differs")
                    authenticate_cache(original, path.parent)
                add_cost(dict(ref, path=str(path)), prior_doc())
        if "stage1_draw_sha256" not in prior:
            for ref in previous.get("shards", []):
                authenticate_cache(read_pin(base, ref), pin(base, ref).path.resolve().parent)
            require(legacy_cells == {(n, f) for f, group in catalog.items() for n in group},
                    "legacy catalog requires original shard caches for every wire")
        require(all((f in units.get(n, ()) or f in menus.get(n, ())) and (n in fixed or (n, f) in owners)
                    for f, group in catalog.items() for n in group), "incomplete prior B2 format menu")
    seen = set()
    verified = set()

    def read_shard(item):
        """Read a shard receipt and the documents that it pins. A missing or damaged document refuses only at its use."""
        index, ref = item
        shard = first if index == 0 and shard_refs else read_pin(base, ref)
        root = pin(base, ref).path.resolve().parent
        if index >= len(shard_refs):
            return shard, root, None, None
        return (shard, root, _held(lambda: read_pin(root, shard["cache"])["catalog"]),
                _held(lambda: read_pin(root, shard["sensitivity"])))

    with digest_batches("corrupt Stage 1 wire") as verify, closing(
            held_reads(enumerate([*shard_refs, *wire_refs]), read_shard)) as shards:
        for (index, _), take in shards:
            repair = index >= len(shard_refs)
            shard, root, read_cache, read_cost = take()
            inputs = shard["inputs"]
            require(inputs["topology"]["sha256"] == spec["topology"]["sha256"], "different Stage 1 topology")
            require(inputs["plan_inputs"]["sha256"] == spec["plan_inputs"]["sha256"], "different Stage 1 plan")
            if repair:
                wire_scale_policy(plan, inputs)
                wire_damping_policy(plan, inputs)
                wire_window_policy(plan, inputs)
                require(all(draw_field(inputs, k) == draw_field(draw_inputs, k)
                            for k in keys if k not in ("image", "k_probes", "seed_base")),
                        "replacement wire uses different calibration or source")
                require_wire_producer_receipt(plan, shard)
                check_wire_origins(plan, shard, expected_wire_producer)
                table = shard["catalog"]
                shard = inputs
            else:
                require(draw_identity(inputs, shard) == draw, "shards used different calibration or source")
                table = read_cache()
            block = by_module.get(shard["block"])
            require(block is not None, "unknown Stage 1 block")
            start, end = shard["start"], shard["end"]
            require((shard["block"], start, end) == (inputs["block"], inputs["start"], inputs["end"])
                    and 0 <= start < end <= len(block["members"]), "wrong B2 shard bounds")
            selected = requested_formats(block, block["members"][start:end], inputs.get("unit_formats"))
            if sparse is None and "unit_formats" in inputs:
                require(selected.keys() == set(block["members"][start:end]) and
                        all(set(menu) == units[n] for n, menu in selected.items()), "incomplete B2 format menu")
            if lookup and not repair and ("embedding_wire" in inputs or not emb["entries"]) and owns_lookup(topology, shard):
                from .pact_campaign_io import embedding_catalog
                require(spec.get("embedding_wire", inputs.get("embedding_wire")) == inputs.get("embedding_wire"),
                        "Stage 1 used a different embedding wire")
                emb_root, records = embedding_catalog(plan, inputs, base) if "embedding_wire" in inputs else (None, {})
                for f, group in records.items():
                    row = group[lookup]
                    path = str(emb_root / row["file"])
                    require(table[f][lookup] == dict(row, file=path, rel_path=path), "embedding cache differs from wire pin")
                selected[lookup] = emb["formats"]
                expected.update((lookup, f) for f in emb["formats"])
            roster = {(n, f) for n, menu in selected.items() for f in menu}
            require(roster <= expected and (sparse is not None or roster.isdisjoint(seen)), "wrong B2 shard roster")
            seen.update(roster)
            require(set(table) == {f for n, f in roster if not (n == lookup and is_raw_embedding_format(f))},
                    "wrong wire shard formats")
            for fmt, group in table.items():
                require(group.keys() == {n for n, menu in selected.items() if fmt in menu}, "wrong wire shard roster")
                checks = []
                for n, record in group.items():
                    for role in catalog_roles(table, fmt, n):
                        path = root / role["file"]
                        check = (path, role["blob_sha256"], role["source_wire_sha256"], role["blob_bytes"])
                        if check not in verified:
                            checks.append(check)
                            verified.add(check)
                        role["rel_path"] = str(path)
                    if repair:
                        require(n in catalog.get(fmt, {}) and (n in fixed or (n, fmt) in owners), "wire repair lacks prior observation")
                    _join_wire_record(catalog, fmt, n, record, repair=repair)
                verify(checks)
            if not repair and shard["block"] not in plan["fixed_members"]:
                cost = read_cost()
                require(cost["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"] and cost["per_unit"].keys() == selected.keys(),
                        "wrong B2 sensitivity plan or roster")
                require(all(cost["per_unit"][n].keys() == set(menu) for n, menu in selected.items()), "incomplete B2 format menu")
                add_cost(dict(shard["sensitivity"], path=str(pin(root, shard["sensitivity"]).path.resolve())), cost)

    require(seen == expected, "incomplete Stage 1 measurements")
    require(not lookup or all((lookup, f) in owners for f in emb["formats"]), "incomplete embedding B2 menu")
    require_wire_damping(plan, catalog)  # prior, fresh and replacement wires
    require_wire_window_source(plan, catalog)
    for ref, doc, keep in docs:
        keep = {n: menu for n, menu in keep.items() if menu}
        if not keep:
            continue
        if keep != doc["per_unit"]:
            raw = codec.encoded(doc | {"per_unit": keep})
            ref = write(output, f"refinement/{codec.sha256(keep)}-{ref['sha256']}.json", raw)
            ref["path"] = str((final_output or output.resolve()) / ref["path"])
        sensitivity.append(ref)
    inputs = draw_inputs
    metadata = {k: inputs[k] for k in ("source_files", "hessian_reference", "plan_inputs", "hout_diags") if k in inputs}
    metadata.update(input_scales=inputs.get("input_scales"), stage1_inputs={k: inputs[k] for k in (*keys, "token_scope") if k in inputs},
                    **binding)
    if policy := routed_hessian_policy(inputs):  # a bare mode or "default" joins as its resolved blend
        metadata["stage1_inputs"]["moe_hessian_eps"] = policy["moe_hessian_eps"]
    if batch != default_batch:
        metadata["stage1_inputs"]["sequence_batch"] = batch
    if decode_always_a16:
        metadata["stage1_inputs"]["decode_always_a16"] = True
    if numeric_class is not None:
        metadata["numeric_class"] = metadata["stage1_inputs"]["numeric_class"] = numeric_class.to_dict()
    if sparse is not None:
        metadata["join_mode"] = "refinement"
    if "proposal" in spec:
        from .pact_campaign_roles import format_lane
        from .pact_frontier_acquisition import propose
        from .pact_continuous_surface import WireCatalog
        observations = defaultdict(dict)
        for _, _, keep in docs:
            for n, menu in keep.items():
                observations[n].update(menu)
        healthy = {n: [f for f in fs if "wire_health" not in observations[n].get(f, {})] for n, fs in menus.items()}
        request = dict(spec["proposal"])
        proposed = request.pop("legal_blocks", None)
        variable = topology["blocks"]
        require(proposed is None or proposed.keys() == {b["module"] for b in variable},
                "proposal differs from pinned topology")
        legal = {}
        for b in variable:
            name, members = b["module"], b["members"]
            if proposed is not None:
                rosters = [dict((n, [f]) for n, f in c["assignment"].items()) for c in proposed[name]["choices"]]
                rosters.extend(proposed[name].get("relaxed_formats", []))
                require(rosters and all(d.keys() == set(members) and all(set(fs) <= set(menus[n]) for n, fs in d.items())
                                        for d in rosters), "proposal differs from pinned topology")
            choices = [dict(assignment=dict.fromkeys(members, f)) for f in sorted(set.intersection(
                *(set(healthy[n]) for n in members)))]
            lanes = defaultdict(lambda: defaultdict(list))
            for n in members:
                for f in sorted(healthy[n]):
                    lanes[format_lane(f)[:2]][n].append(f)
            legal[name] = dict(layer=b["layer_index"], choices=choices,
                               structure="routed_moe" if name in plan["stacks"] else "dense",
                               relaxed_formats=[d for d in lanes.values() if len(d) == len(members) > 1])
        # Stage 1 has no resident census. Stage 3 binds the verified fixed and variable owners.
        report = propose(observations, legal, inventory=WireCatalog(catalog, output), scope=draw,
                         fit_capture=(plan, draw_inputs, base), **request)
        write(output, "acquisition.json", codec.encoded(report))
    write(output, "catalog.json", codec.encoded(dict(catalog=catalog, stage1_draw_sha256=draw,
        sensitivity_shards_sha256=sensitivity_shards_digest(sensitivity), **metadata)))
    write(output, "sensitivity.json", codec.encoded(sensitivity))
