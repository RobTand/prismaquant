"""Rank order and ownership shared by PACT export, live workers and evidence readers."""
from .contract_checks import exact_json_equals
from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_io import require


def worker_count(plan, *declarations):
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
    ranks = [{} for _ in range(worker_count(plan))]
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
    return dict(tp_size=tp, ep_size=plan["expert_parallel"], world_size=len(frames),
                ranks=[dict(rank=r, tp_rank=r % tp, ep_rank=r // tp, local_expert_ids=ids,
                            rank_frames_sha256=codec.sha256(frames[r])) for r, ids in enumerate(expert_ranks(plan))])


def require_expert_ranks(plan, rows):
    """Compare the observed global-to-local maps with every TP copy of the EP partition."""
    tp, ep = plan["tensor_parallel"], plan["expert_parallel"]
    owners = expert_ranks(plan)
    require(plan["stacks"] and len(rows) == len(owners), "incomplete live worker replies or missing EP stacks")
    roster = {m: list(range(s["experts"])) for m, s in plan["stacks"].items()}
    for rank, (row, expected) in enumerate(zip(rows, owners, strict=True)):
        coordinates = dict(world_rank=rank, world_size=len(rows), tp_size=tp, ep_size=ep,
                           tp_rank=rank % tp, ep_rank=rank // tp)
        require(all(exact_json_equals(row.get(k), v) for k, v in coordinates.items())
                and isinstance(row.get("host"), str) and row["host"].strip(), "invalid EP worker coordinates")
        require(exact_json_equals(row.get("global_expert_order"), roster), "different global expert roster")
        local = row.get("local_expert_ids")
        require(exact_json_equals(local, expected) and row.get("local_expert_map_sha256") == codec.sha256(local),
                "live expert partition differs from producer")
