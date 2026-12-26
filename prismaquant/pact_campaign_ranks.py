"""Rank order and ownership shared by PACT export, live workers and evidence readers."""
from .contract_checks import exact_json_equals
from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_io import require


def campaign_rank_count(plan, *declarations):
    """Check the physical dimensions and any explicit claims about the worker count."""
    tp, ep = plan.get("tensor_parallel"), plan.get("expert_parallel", 1)
    require(type(tp) is int and tp > 0 and type(ep) is int and ep > 0,
            "tensor_parallel and expert_parallel must be positive integers")
    for doc in (plan, *declarations):
        for key, n in (("tensor_parallel", tp), ("tp_size", tp), ("expert_parallel", ep),
                       ("ep_size", ep), ("world_size", tp * ep)):
            if key in doc:
                dimension = {"tensor_parallel": "tp_size", "expert_parallel": "ep_size"}.get(key, key)
                require(type(doc[key]) is int and doc[key] == n, f"{dimension} differs from plan")
    return tp * ep


def expert_ranks(plan):
    """Map each world rank to the producer's ordered local expert IDs, per stack."""
    tp, ep = plan["tensor_parallel"], plan["expert_parallel"]
    ranks = [{} for _ in range(campaign_rank_count(plan))]
    strategy = plan.get("engine_options", {}).get("expert_placement_strategy", "linear")
    require(strategy in ("linear", "round_robin"), "invalid EP placement")
    for module, layout in plan["stacks"].items():
        count = layout["experts"]
        require(type(count) is int and count >= ep, f"invalid global expert roster for {module}")
        width, extra = divmod(count, ep)
        for r, rank in enumerate(ranks):
            owner = r // tp
            start = owner * width + min(owner, extra)
            rank[module] = (list(range(owner, count, ep)) if strategy == "round_robin" else
                            list(range(start, start + width + (owner < extra))))
    return ranks


def producer_parallelism(plan, frames):
    tp = plan["tensor_parallel"]
    owners = expert_ranks(plan)
    require(len(frames) == len(owners), "producer frame count differs from plan")
    return dict(tp_size=tp, ep_size=plan["expert_parallel"], world_size=len(frames),
                ranks=[dict(rank=r, tp_rank=r % tp, ep_rank=r // tp, local_expert_ids=ids,
                            rank_frames_sha256=codec.sha256(frames[r])) for r, ids in enumerate(owners)])


def producer_fit(fit, plan, binding=None):
    """The runtime fits the TP ranks only (serving_parts.per_rank_fit_items); an EP world adds the placement
    that its export binding authenticates. A fit without a binding is returned unchanged."""
    if fit is None or plan.get("expert_parallel", 1) == 1 or "ep_size" in fit or not binding:
        return fit
    bound = binding.get("parallelism")
    require(bound is not None and fit.get("tp_size") == plan["tensor_parallel"]
            and bound == producer_parallelism(plan, binding["rank_frames"]), "unauthenticated EP producer fit")
    return {k: v for k, v in fit.items() if k != "ranks"} | {k: bound[k] for k in ("ep_size", "world_size", "ranks")}


def require_collective_bytes(traffic):
    require(type(traffic) is int and traffic >= 0, "invalid EP traffic in collective_bytes")
    return traffic


def require_expert_ranks(plan, rows):
    """Compare the observed global-to-local maps with every TP copy of the EP partition."""
    tp, ep = plan["tensor_parallel"], plan["expert_parallel"]
    owners = expert_ranks(plan)
    require(plan["stacks"] and len(rows) == len(owners), "incomplete live worker replies or missing EP stacks")
    roster = {m: list(range(s["experts"])) for m, s in plan["stacks"].items()}
    for rank, (row, expected) in enumerate(zip(rows, owners, strict=True)):
        # Gather order fixes the world rank. Each position permits exactly one TP and EP pair.
        coordinates = dict(world_rank=rank, world_size=len(rows), tp_size=tp, ep_size=ep,
                           tp_rank=rank % tp, ep_rank=rank // tp)
        require(isinstance(row, dict) and all(exact_json_equals(row.get(k), v) for k, v in coordinates.items())
                and isinstance(row.get("host"), str) and row["host"].strip(), "invalid EP worker coordinates")
        if "collective_bytes" in row:
            require_collective_bytes(row["collective_bytes"])
        require(exact_json_equals(row.get("global_expert_order"), roster), "different global expert roster")
        local = row.get("local_expert_ids")
        require(exact_json_equals(local, expected) and row.get("local_expert_map_sha256") == codec.sha256(local),
                "live expert partition differs from producer")


def require_campaign_fit_ranks(plan, fit):
    """Each producer fit rank has one physical TP and EP coordinate."""
    require(isinstance(fit, dict) and "tp_size" in fit, "missing catalog tp_size")
    if plan.get("expert_parallel", 1) > 1:
        require("ep_size" in fit, "missing catalog ep_size")
    degree = campaign_rank_count(plan, fit)
    ranks = fit.get("ranks")
    require(isinstance(ranks, list) and all(isinstance(row, dict) and type(row.get("rank")) is int for row in ranks)
            and sorted(row["rank"] for row in ranks) == list(range(degree)), "incomplete catalog fit ranks")
    for row in ranks:
        owner, lane = divmod(row["rank"], plan["tensor_parallel"])
        campaign_rank_count(plan, row)
        for key, n in (("tp_rank", lane), ("ep_rank", owner), ("world_rank", row["rank"])):
            if key in row:
                require(exact_json_equals(row[key], n), "different catalog fit ranks")
