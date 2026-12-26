"""Price native teacher projections against the exact wires they export."""
from collections import defaultdict
from contextlib import ExitStack, closing, contextmanager, nullcontext
from functools import cache, partial
from itertools import batched
from math import inf, isfinite, nextafter
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

from .digests import DIRECT_ASCII_STRICT as codec
from .layer_major import LayerMajor, auxiliary_bytes, call_batch, decoder_output
from .pact_campaign_wire import STAGE1_TILE_ELEMENTS, pqx_wires, native_cell, pqx_format, rank_local_activation, trellis_lane
from .pact_b2_rows import B2Rows, host_rows, ordered_sum, scale_row_batch
from .fold_alias import base_format, fold_alias, is_fold
from .pact_embedding import is_raw_embedding_format
from .calibration_replicas import ReplicaStop, check_replicas, replica_devices, replica_windows, scratch_shares
from .pact_campaign_io import shard_suffix, captured_trace, read_tensors, measured_environment, pin, pinned_snapshot, read_pin, require, require_trace_pair, trace_digests, write


def block_projections(plan, block, members, modules, profile, *, sparse=False):
    """Resolve producer members to their native Linear or packed parameter views."""
    weights, dense, groups = {}, {}, defaultdict(dict)
    member_set = set(members)
    packed = None
    for name in members:
        if name in plan["expert_units"]:
            unit = plan["expert_units"][name]
            module = modules[block["module"]]
            parent = profile.packed_expert_parent_for_projection(name.rsplit(".", 1)[1])
            roles = profile.packed_expert_projection_names(parent)
            expert = unit["expert"]
            names = tuple(f"{block['module']}.{expert}.{role}" for role in roles)
            require(sparse or set(names) <= member_set, "expert shard splits a native projection")
            groups[parent][expert] = names
            weights[name] = getattr(module, parent)[expert].chunk(len(roles), 0)[names.index(name)]
            packed = module, groups
        else:
            dense[name] = modules[name]
            weights[name] = dense[name].weight
    return weights, dense, packed


class _SwiGLU(NamedTuple):
    up: str
    down: str
    limit: float | None
    pre_down_expert: int | None = None


def _swiglu_taps(dense, stacks, modules, priced):
    """Complete only the tapped roster. Keep the priced weights and menus unchanged."""
    import torch
    from .grouped_experts import silu_activation

    def silu(owner):
        fn = getattr(owner, "act_fn", None)
        if fn is not None:
            return silu_activation(fn) or fn is torch.nn.functional.silu
        cls = type(owner)
        return (cls.__module__.split(".")[-1], cls.__name__) in {
            ("modeling_deepseek_v41", "SharedExpert"), ("modeling_lfm2_moe", "Lfm2MoeMLP"),
            ("modeling_lfm2", "Lfm2MLP"), ("modeling_glm5_next", "Glm5NextTextExperts")}

    def limit(owner):
        return getattr(owner, "swiglu_limit", getattr(owner, "limit", None))

    gates = {}
    siblings = {"gate_proj": ("up_proj", "down_proj"), "w1": ("w3", "w2")}
    for name in tuple(dense):
        parent, dot, role = name.rpartition(".")
        owner = modules.get(parent)
        if role in siblings and silu(owner):
            up, down = (parent + dot + r for r in siblings[role])
            if up in modules and down in modules:
                dense.update({up: modules[up], down: modules[down]})
                gates[name] = _SwiGLU(up, down, limit(owner))
    siblings["gate"] = "up", "down"
    for owner, groups, _ in stacks:
        if not silu(owner):
            continue
        for expert, names in groups.get("gate_up_proj", {}).items():
            if len(names) != 2 or names[0] not in priced:
                continue
            gate, up = names
            prefix, dot, role = gate.rpartition(".")
            if role not in siblings or up != prefix + dot + siblings[role][0]:
                continue
            down, = groups.setdefault("down_proj", {}).setdefault(expert, (prefix + dot + siblings[role][1],))
            pre = expert if getattr(owner, "pre_down_routing_weight", False) else None
            gates[gate] = _SwiGLU(up, down, limit(owner), pre)
    return gates


def require_fit_routes(top_k_index, top_k_weights, routes):
    import torch
    expected_ids, expected_weights = routes()
    require(torch.equal(top_k_index, expected_ids), "native expert routes differ from calibration")
    if expected_weights is not None:
        require(torch.equal(top_k_weights, expected_weights), "native routing weights differ from calibration")


def _packed_forward_tap(module, groups, observe, routes):
    import torch
    from torch.nn import functional as F
    from .sensitivity_probe import _packed_expert_slice_index

    original, linear = module.forward, F.linear

    def tapped(x, weight, bias=None):
        out = linear(x, weight, bias)
        for parameter, units in groups.items():
            expert = _packed_expert_slice_index(weight, getattr(module, parameter))
            if expert in units:
                names = units[expert]
                observe(names, x, weight.chunk(len(names), dim=0), out)
                break
        return out

    def forward(hidden_states, top_k_index, top_k_weights):
        require_fit_routes(top_k_index, top_k_weights, routes)
        if groups:
            with patch.object(F, "linear", tapped):
                return original(hidden_states, top_k_index, top_k_weights)
        return original(hidden_states, top_k_index, top_k_weights)

    return patch.object(module, "forward", forward)


class _GroupRoutes:
    """Bind the live route check and the row plan to the same CPU trace."""

    def __init__(self, trace, sequences, experts, device):
        import torch
        from .grouped_experts import expert_rows

        ids, weights = _stage1_route_at(trace, sequences)
        require(bool(((ids >= 0) & (ids < experts)).all()), "a tapped stack received sentinel expert ids")
        self.expected = ids.to(device), weights.to(device) if weights is not None else None
        tokens, pairs, ends, _ = expert_rows(ids, experts)
        self.starts = [0, *ends.tolist()]
        self.batch = len(sequences)
        if self.batch > 1:
            # Stable grouping keeps slot then token order, even across disjoint runs of one sequence.
            expert = ids.flatten()[pairs].long()
            owners = expert * self.batch + tokens // trace["topk_ids"].shape[1]
            counts = torch.bincount(owners, minlength=experts * self.batch)
            self.offsets = [0, *counts.cumsum(0).tolist()]
            self.indices = (owners.argsort(stable=True) - torch.tensor(self.starts, device=expert.device)[expert]).to(device)

    def __call__(self):
        return self.expected

    def positions(self, expert):
        if self.batch == 1:
            return None
        base = expert * self.batch
        offsets = self.offsets[base:base + self.batch + 1]
        return {b: self.indices[i:j] for b, (i, j) in enumerate(zip(offsets, offsets[1:])) if i < j}


def _grouped_expert_tap(module, groups, observe, routes):
    """Tap a ``prismaquant.grouped_experts`` stack: one zero tap per projection over its sorted rows.

    Supply the planned positions per sequence or the live token of each row.
    """
    from . import grouped_experts

    native = module.forward
    parents = ("gate_up_proj", "down_proj")
    require(groups.keys() <= set(parents), "unexpected packed expert parameter")

    def forward(hidden_states, top_k_index, top_k_weights):
        require_fit_routes(top_k_index, top_k_weights, routes)
        if not groups:
            return native(hidden_states, top_k_index, top_k_weights)
        record = {}
        out = grouped_experts.experts(module, hidden_states, top_k_index, top_k_weights, record)
        plan = routes if isinstance(routes, _GroupRoutes) else None
        starts = plan.starts if plan else [0, *record["ends"].tolist()]
        require(starts[-1] == top_k_index.numel() and (plan is not None or not (top_k_index < 0).any()),
                "a tapped stack received sentinel expert ids")
        for parent, tap in zip(parents, record["taps"]):
            for expert, names in sorted(groups.get(parent, {}).items()):
                start, end = starts[expert], starts[expert + 1]
                if end > start:
                    split = dict(positions=plan.positions(expert)) if plan else dict(tokens=record["rows"][start:end])
                    observe(names, record[parent][start:end], getattr(module, parent)[expert].chunk(len(names), 0),
                            tap, rows=(start, end), **split)
        return out

    return patch.object(module, "forward", forward)


@contextmanager
def projection_taps(dense, packed, observe, *, capture_packed=None):
    """Observe Linear outputs and check routing on each native packed stack."""
    def hook(name, module, args, out):
        observe((name,), args[0], (module.weight,), out)

    with ExitStack() as taps:
        for name, module in dense.items():
            taps.enter_context(module.register_forward_hook(partial(hook, name)))
        for module, groups, routes in packed:
            override = None if capture_packed is None else capture_packed.get(module)
            from .grouped_experts import active
            tap = _grouped_expert_tap if active(module) else _packed_forward_tap
            taps.enter_context(tap(module, groups, observe, routes) if override is None
                               else patch.object(module, "forward", partial(override, routes)))
        yield


def _decode_row_mask(decode_mask, rows, groups, name):
    import torch

    if decode_mask is None:
        return None
    require(isinstance(decode_mask, torch.Tensor) and decode_mask.dtype == torch.bool,
            f"decode_mask must be a bool tensor for {name}")
    mask = decode_mask.reshape(-1)
    if groups is not None and mask.numel() * groups == rows.shape[0]:
        mask = mask.repeat_interleave(groups)
    require(mask.numel() == rows.shape[0],
            f"decode_mask length {mask.numel()} does not match activation rows {rows.shape[0]} for {name}")
    return mask.to(device=rows.device)


def _projection_scores(name, weight, g, x, rows, renders, contracts, maxima, *, deltas=None, rank_k=None, groups=None,
                       decode_mask=None, return_parts=False, upgrade_contracts=None):
    sample = g, x, rows, {} if deltas is None else deltas, decode_mask
    return _projection_batch(name, weight, [sample], renders, contracts, maxima, rank_k, groups,
                             return_parts=return_parts, upgrade_contracts=upgrade_contracts)[0]


def _projection_batch(name, weight, samples, renders, contracts, maxima, rank_k, groups, *,
                      return_parts=False, upgrade_contracts=None, gates=None):
    import torch
    from .perturbed_x_cache import _activation_qdq

    all_contracts = dict(contracts)
    if upgrade_contracts:
        for up_key, up_val in upgrade_contracts.items():
            all_contracts.setdefault(up_key, up_val)
    visits = []
    for sample in samples:
        if len(sample) == 4:
            g, x, rows, dx = sample
            decode_mask = None
        elif len(sample) == 5:
            g, x, rows, dx, decode_mask = sample
        else:
            raise ValueError(f"unexpected projection sample arity {len(sample)} for {name}")
        if rank_k is not None:
            require(type(rank_k) is int and rank_k > 0 and x.shape[-1] % rank_k == 0, f"invalid rank K for {name}")
            dx = dx.setdefault(rank_k, {})
        row_mask = _decode_row_mask(decode_mask, rows, groups, name)
        if row_mask is None:
            slot = dx
        else:
            masked_cache = dx.setdefault("_decode_masked", [])
            slot = None
            for cached_mask, cached_slot in masked_cache:
                if (cached_mask.shape == row_mask.shape and cached_mask.device == row_mask.device
                        and bool(torch.equal(cached_mask, row_mask))):
                    slot = cached_slot
                    break
            if slot is None:
                slot = {}
                masked_cache.append((row_mask.clone(), slot))
        for key, (spec, _) in all_contracts.items():
            if key is not None and key not in slot:
                if row_mask is None or not bool(row_mask.any()):
                    inputs = x.reshape(-1, rank_k) if rank_k is not None and rank_local_activation(spec) else x
                    qx = _activation_qdq(inputs, spec, maxima if spec.static_activation_contract else {}, name, fp32=True)
                    slot[key] = qx.reshape_as(rows).float() - rows
                elif bool(row_mask.all()):
                    slot[key] = torch.zeros_like(rows)
                else:
                    prompt_rows = ~row_mask
                    prompt_x = x.reshape(-1, x.shape[-1])[prompt_rows]
                    prompt_inputs = (prompt_x.reshape(-1, rank_k)
                                     if rank_k is not None and rank_local_activation(spec) else prompt_x)
                    qx = _activation_qdq(prompt_inputs, spec, maxima if spec.static_activation_contract else {},
                                         name, fp32=True)
                    delta = torch.zeros_like(rows)
                    delta[prompt_rows] = qx.reshape_as(prompt_x).float() - rows[prompt_rows]
                    slot[key] = delta
        if groups is not None:
            width = g.shape[-1]
            require(x.shape[-2] == groups and groups * width == weight.shape[0], f"grouped projection differs for {name}")
        visits.append((g, rows, slot))
    if gates:
        return [_gate_scores(name, weight, rows, dx, gate, renders, contracts, return_parts, upgrade_contracts)
                for (_, rows, dx), gate in zip(visits, gates, strict=True)]
    if groups is None:
        return _tiled_scores(name, weight, visits, renders, contracts,
                             return_parts=return_parts, upgrade_contracts=upgrade_contracts)
    # Apply activation quantization once. Sum signed group contributions before the per-probe square.
    totals = [({}, {}, {}) if return_parts else {} for _ in visits]
    for i in range(groups):
        part = slice(i * width, (i + 1) * width)
        views = {(name, fmt): renders[name, fmt][part] for _, formats in contracts.values() for fmt in formats}
        sliced = [(g[..., i::groups, :], rows[i::groups], {k: dx[k][i::groups] for k in all_contracts if k is not None})
                  for g, rows, dx in visits]
        scores = _tiled_scores(name, weight[part], sliced, views, contracts,
                               return_parts=return_parts, upgrade_contracts=upgrade_contracts)
        if return_parts:
            for (tot_j, tot_w, tot_u), (val_j, val_w, val_u) in zip(totals, scores, strict=True):
                for fmt, score in val_j.items():
                    tot_j[fmt] = tot_j.get(fmt, 0) + score
                for fmt, score in val_w.items():
                    tot_w[fmt] = tot_w.get(fmt, 0) + score
                for fmt, score in val_u.items():
                    tot_u[fmt] = tot_u.get(fmt, 0) + score
        else:
            for total, values in zip(totals, scores, strict=True):
                for fmt, score in values.items():
                    total[fmt] = total.get(fmt, 0) + score
    return totals


def _weight_delta(name, source, rendered):
    import torch

    require(rendered.dtype in (source.dtype, torch.float32), f"render dtype differs from source for {name}")
    work = torch.empty_like(rendered, dtype=torch.float32)
    # The input dtypes select the subtraction precision before the FP32 accumulation.
    return torch.sub(rendered, source, out=work)


def _gate_scores(name, weight, rows, dx, gate, renders, contracts, return_parts, upgrades):
    """Recompute the finite change at the product, holding the up branch fixed."""
    from torch.nn import functional as F

    up, down, grad, route, limit, biases, active = gate
    probes = len(grad)
    grad = grad.flatten(0, 1).float()
    budget = min(weight.numel(), max(weight.shape[1], STAGE1_TILE_ELEMENTS))
    step = max(1, budget // max(weight.shape[1], len(grad)))
    joint, only, upgraded = {}, {}, {}
    for start in range(0, len(weight), step):
        tile = slice(start, start + step)
        gh = (grad @ down[:, tile].detach().float()).view(probes, len(rows), -1)
        if route is not None:
            gh.mul_(route)
        active.logical_or_(gh.any())
        if not contracts:
            continue
        source = weight[tile].detach()
        g, u = (F.linear(rows, w.float(), b[tile].detach().float() if b is not None else None)
                for w, b in zip((source, up[tile].detach()), biases, strict=True))
        if limit:
            u.clamp_(-limit, limit)
        base = F.silu(g.clamp(max=limit) if limit else g)

        def add(table, fmt, delta):
            changed = g + delta
            if limit:
                changed.clamp_(max=limit)
            dh = F.silu(changed, inplace=True).sub_(base).mul_(u)
            z = gh.flatten(1) @ dh.flatten()
            table[fmt] = table.get(fmt, 0) + z

        for key, (_, formats) in contracts.items():
            for fmt in formats:
                rendered = renders[name, fmt][tile].detach()
                dg = rows @ _weight_delta(name, source, rendered).T
                if return_parts:
                    add(only, fmt, dg)
                add(joint, fmt, dg if key is None else dg + dx[key] @ rendered.float().T)
                for upgrade, (_, menu) in (upgrades or {}).items():
                    if fmt in menu:
                        add(upgraded, fmt, dg + dx[upgrade] @ rendered.float().T)
    return (joint, only, upgraded) if return_parts else joint


def _tiled_scores(name, weight, visits, renders, contracts, *, return_parts=False, upgrade_contracts=None):
    import torch

    budget = min(weight.numel(), max(weight.shape[1], STAGE1_TILE_ELEMENTS))
    single = visits[0][0].ndim == 2
    sums = [({}, {}, {}) for _ in visits]
    layouts = defaultdict(list)
    for (g, rows, dx), (w_sum, a_sum, up_sum) in zip(visits, sums, strict=True):
        # A different routed row count can change the original reduction boundaries.
        width = g.numel() // g.shape[-1]
        step = max(1, budget // max(weight.shape[1], width))
        layouts[step].append((g, rows, dx, w_sum, a_sum, up_sum))

    def score_tile(batch, tile, step):
        source = weight[tile].detach()
        if single:
            grads = [g[..., tile].float() for g, *_ in batch]
            gw = [grad.T @ rows for grad, (_, rows, *_) in zip(grads, batch)]
        else:
            # Keep the shared FP32 cotangents within half the tile workspace.
            grads = [g[..., tile].float().reshape(len(g), -1) if len(g) * len(rows) * step <= budget else None
                     for g, rows, *_ in batch]

        def project(i, g, inputs):
            flat = (inputs @ work.T).reshape(-1)
            if grads[i] is not None:
                return grads[i] @ flat
            chunk = max(1, budget // max(1, len(inputs) * step))
            return torch.cat([g[p:p + chunk, :, tile].float().reshape(-1, flat.numel()) @ flat
                              for p in range(0, len(g), chunk)])

        for key, (_, formats) in contracts.items():
            if single and key is not None:
                ga = [grad.T @ dx[key] for grad, (_, _, dx, *_) in zip(grads, batch)]
            for fmt in formats:
                rendered = renders[name, fmt][tile].detach()
                work = _weight_delta(name, source, rendered)
                for i, (g, rows, _, w_sum, _, _) in enumerate(batch):
                    w = (gw[i] * work).sum() if single else project(i, g, rows)
                    w_sum[fmt] = w_sum[fmt] + w if fmt in w_sum else w
                if key is not None:
                    if not single:
                        work.copy_(rendered)
                    for i, (g, _, dx, _, a_sum, _) in enumerate(batch):
                        a = (ga[i] * rendered).sum() if single else project(i, g, dx[key])
                        a_sum[fmt] = a_sum[fmt] + a if fmt in a_sum else a
                del work
            if single and key is not None:
                del ga

        if upgrade_contracts:
            for up_key, (_, up_formats) in upgrade_contracts.items():
                if not up_formats:
                    continue
                if single:
                    ga_up = [grad.T @ dx[up_key] for grad, (_, _, dx, *_) in zip(grads, batch)]
                for fmt in up_formats:
                    rendered = renders[name, fmt][tile].detach()
                    if not single:
                        work = torch.empty_like(rendered, dtype=torch.float32)
                        work.copy_(rendered)
                    for i, (g, _, dx, _, _, up_sum) in enumerate(batch):
                        a = (ga_up[i] * rendered).sum() if single else project(i, g, dx[up_key])
                        up_sum[fmt] = up_sum[fmt] + a if fmt in up_sum else a
                    if not single:
                        del work
                if single:
                    del ga_up

    for step, compatible in layouts.items():
        # Two sets of grad, gw, ga plus work and one product fit the eight FP32 tiles in stage1_space.
        largest = max(g.numel() // g.shape[-1] for g, *_ in compatible) * step
        limit = 2 if single else max(1, 4 * budget // max(1, largest))
        for batch in batched(compatible, min(len(compatible), limit)):
            for start in range(0, weight.shape[0], step):
                score_tile(batch, slice(start, start + step), step)
    if return_parts:
        return [
            ({fmt: w[fmt] + a[fmt] if fmt in a else w[fmt] for fmt in w},
             w,
             {fmt: w[fmt] + u for fmt, u in up.items()})
            for w, a, up in sums
        ]
    return [{fmt: w[fmt] + a[fmt] if fmt in a else w[fmt] for fmt in w} for w, a, _ in sums]


#: The two B2 weight-delta contracts. A trellis render (URTQ1 or legacy EXL3) is the FP32 decode and subtracts in FP32; every
#: other render keeps the source dtype, whose subtraction rounds dW to that dtype before the FP32 accumulation.
SOURCE_DTYPE_DELTA = "source_dtype_render_and_delta_with_fp32_accumulation"
FP32_DELTA = "fp32_render_and_delta_with_fp32_accumulation"


def weight_delta_contract(fmt):
    return FP32_DELTA if trellis_lane(fmt) is not None else SOURCE_DTYPE_DELTA


def weight_delta_fields(formats):
    """Sensitivity fields: the legacy single contract when every format keeps it, else one contract per format."""
    contracts = {fmt: weight_delta_contract(fmt) for fmt in sorted(set(formats))}
    if set(contracts.values()) <= {SOURCE_DTYPE_DELTA}:
        return dict(weight_delta_contract=SOURCE_DTYPE_DELTA)
    return dict(weight_delta_contracts=contracts)


def stage1_a16_only_members(plan, rosters):
    """PQX members whose native FP8 leaves execute at A16 in vllm-pqx (untied output heads and routed experts)."""
    if plan.get("lane") != "pqx":
        return frozenset()
    sources = plan.get("source_keys") or {}
    head = plan["output_head_tensor"] if "output_head_tensor" in plan else (
        "lm_head.weight" if sources.get("lm_head") == "lm_head.weight" else None
    )
    stacks = plan.get("stacks") or {}
    fixed = plan.get("fixed_members") or {}
    return frozenset(
        m for _, block, members, _ in rosters if block["module"] not in fixed
        for m in members
        if block["module"] in stacks
        or (head is not None and (sources.get(block["module"]) == head or sources.get(m) == head))
    )


class B2Part(NamedTuple):
    """One sequence shard's B2 terms on the host. ``terms`` maps a table and a cell to its ``(global row, value)`` pairs.

    ``identity`` binds the caller's draw and wave with the activation policy, ``masks`` each row's decode mask."""
    rows: range
    probes: int
    roster: frozenset
    terms: dict
    seen: dict
    by_bits: dict
    sequence_rows: B2Rows | None
    identity: str = ""
    masks: tuple = ()


def _host_scalars(table):
    """Read a table of device scalars in one transfer."""
    import torch
    return dict(zip(table, torch.stack([v.double() for v in table.values()]).tolist(), strict=True)) if table else {}


def _check_b2_part(part, roster, units, act_bits, visits, raw, keep_rows):
    """Require every expected visit once in each table of one shard, and the same visits in its counts and signed rows.

    ``visits`` gives the global rows that the draw or the route trace assigns to a unit. All cells of a unit share
    them. A ``raw`` lookup cell has no term. ``act_bits`` names the cells that need their A16, and from A4 their A8, rows."""
    from .pact_act_contract_guard import A16_BITS

    rows_of = {}
    for table, cells in part.terms.items():
        for key, terms in cells.items():
            rows = rows_of[table, key] = [n for n, _ in terms]
            require(key in roster and (key not in raw or not terms) and (table == "total" or key in act_bits)
                    and all(a < b for a, b in zip(rows, rows[1:]))
                    and all(n in part.rows for n in rows)
                    and all(type(v) is float and isfinite(v) and v >= 0 for _, v in terms), f"{key}: invalid B2 shard terms")
    if keep_rows:
        require(part.sequence_rows._z.keys() <= roster - raw - act_bits.keys(), "foreign signed B2 rows")
    expected = {name: [n for n in rows if n in part.rows] for name, rows in visits.items()}
    nonzero = defaultdict(int)
    for key in sorted(roster - raw):
        rows = rows_of.get(("total", key), [])
        require(rows == expected.setdefault(key[0], rows), f"{key}: B2 shard visits differ from the draw")
        nonzero[key[0]] = max(nonzero[key[0]], sum(v > 0 for _, v in part.terms["total"].get(key, ())))
        upgrades = {"a16": A16_BITS} | ({"a8": 8} if act_bits[key] == 4 else {}) if key in act_bits else {}
        for table in ("a16", "a8"):
            require(rows_of.get((table, key), []) == (rows if table in upgrades else []),
                    f"{key}: B2 shard misses paired activation terms")
        if not keep_rows:
            continue
        signed = part.by_bits.get(key, {})
        if key not in act_bits:
            signed = {None: part.sequence_rows._z[key]} if key in part.sequence_rows._z else {}
        tables = {None: "total"} if key not in act_bits else {act_bits[key]: "total"} | {b: t for t, b in upgrades.items()}
        require(signed.keys() == (tables.keys() if rows else set()) and all(sorted(held) == rows for held in signed.values())
                and all(z.shape == (part.probes,) for held in signed.values() for z in held.values()),
                f"{key}: signed B2 rows differ from their terms")
        replay = _host_scalars({(b, n): z.square().sum() / (2 * part.probes) for b, held in signed.items() for n, z in held.items()})
        require(all(replay[b, n] == v for b, t in tables.items() for n, v in part.terms[t].get(key, ())),
                f"{key}: signed B2 rows differ from their terms")
    require(part.by_bits.keys() <= act_bits.keys(), "foreign signed B2 rows")
    for name in units | part.seen.keys():
        rows, count = expected.get(name, part.rows), part.seen.get(name)
        require(name in units and (count is None and not (rows and name in expected)
                                   or type(count) is int and nonzero[name] <= count <= len(rows)), f"{name}: invalid gradient count")


def _join_b2(parts, sequences, probes, roster, *, units=None, act_bits=None, visits=None, raw=frozenset(), keep_rows=False,
             identity="", masks=()):
    """Check that the shards tile the draw once. Then left-fold each cell in global row order: no shard gives a sum."""
    parts = sorted(parts, key=lambda part: part.rows.start)
    require(all(part.rows and part.rows.step == 1 for part in parts) and [n for part in parts for n in part.rows] == list(range(sequences)),
            "missing, repeated or foreign B2 sequence shard")
    require(all(part.probes == probes and part.roster == roster for part in parts), "B2 shards differ in probes or priced cells")
    require(all(part.identity == identity and part.masks == masks[part.rows.start:part.rows.stop] for part in parts),
            "B2 shards differ in their draw, renders or activation policy")
    require(not keep_rows or all(part.sequence_rows is not None for part in parts), "a B2 shard has no per-sequence rows")
    for part in parts:
        _check_b2_part(part, roster, {n for n, _ in roster} if units is None else set(units), act_bits or {}, visits or {},
                       raw, keep_rows)
    folded = []
    for table in ("total", "a16", "a8"):
        values = defaultdict(list)
        for part in parts:
            for key, terms in part.terms[table].items():
                values[key].extend(v for _, v in terms)
        folded.append({key: ordered_sum(terms) for key, terms in values.items()})
    seen, by_bits = defaultdict(int), {}
    for part in parts:
        for name, count in part.seen.items():
            seen[name] += count
        for key, bits in part.by_bits.items():
            for bit, rows in bits.items():  # The checked shards hold disjoint rows.
                by_bits.setdefault(key, {}).setdefault(bit, {}).update(rows)
    return *folded, dict(seen), by_bits


def measure_b2(fit_ids, dense, renders, formats, maxima, probes, unrouted=frozenset(), *,
               structures=None, windows=(), early_stop_bounds=None, rank_k=None, profile=None, batch=1,
               unscored=frozenset(), sequence_rows=None, decode_always_a16=False, completion_mask=None,
               a16_only=frozenset(), shard=None, parts=None, identity=None, visits=None, swiglu=None, route_trace=None):
    """Accumulate half the squared joint W+A+WA projection per sequence and probe over tap ``windows``.

    Each window is one fit sequence, in ``fit_ids`` order. ``sequence_rows`` (a ``pact_b2_rows.B2Rows``) also keeps the
    per-sequence B2, the signed projections and the output-scale rows of each weight-only projection owner.

    ``unscored`` (``_causally_unscored``) names the routed experts that a position-masked draw routes only where no
    priced logit reads them. Each must receive an exact zero cotangent, its measured zero B2 with no sequence with
    gradient. Every other routed, dense or embedding owner needs a nonzero cotangent.

    With ``shard``, ``fit_ids`` holds the global rows ``shard`` and the call returns a ``B2Part``. The call that takes
    every ``parts`` folds them and applies each whole-draw rule: the envelope, coverage and nonzero cotangents.
    ``identity`` binds the shards to one draw and one wave of renders: the values alone cannot show another draw. ``visits`` maps each routed unit to the global
    rows that its route trace visits. A dense owner visits every row."""
    import torch
    from .format_registry import get_format
    from .joint_served_activation import format_activation_maxima
    from .pact_act_contract_guard import A16_BITS, CONTRACT_EXECUTABLE_ACT_BITS, monotonic_activation_losses
    from .perturbed_x_cache import _activation_max_abs_lookup
    from .sensitivity_probe import grouped_linear_groups

    grouped = {n: grouped_linear_groups(m, profile) for n, m in dense.items()}
    menus = formats if isinstance(formats, dict) else dict.fromkeys((name for name, _ in renders), formats)
    spec_for = cache(get_format)
    require((unrouted | unscored).isdisjoint(dense), "dense owner marked unrouted or causally unscored")
    require(probes > 0 and fit_ids.ndim == 2 and fit_ids.numel() > 0, "empty B2 calibration")
    require(type(decode_always_a16) is bool, "decode_always_a16 must be a bool")
    contracts = {}
    upgrade_contracts = {}
    act_bits_by_key, policy = {}, []
    for name, menu in menus.items():
        if name in unrouted or structures and structures[name] == "embedding":
            continue
        groups = {}
        upgrades = {}
        for fmt in dict.fromkeys(menu):
            spec = spec_for(base_format(fmt), structure=structures[name] if structures is not None else None)
            act_changes = spec.act_quant_changes_input and name not in a16_only
            maximum = (_activation_max_abs_lookup(format_activation_maxima(maxima, spec), name)
                       if act_changes and spec.static_activation_contract else None)
            key = (spec.activation_contract or spec.activation_quantize_dequantize, spec.act_bits,
                   spec.act_group_size, spec.static_activation_contract, maximum) if act_changes else None
            groups.setdefault(key, (spec, []))[1].append(fmt)
            if act_changes:
                policy.append([name, fmt, str(spec.activation_contract), str(spec.act_bits), str(spec.act_group_size),
                               None if maximum is None else float(maximum)])
            if decode_always_a16 and act_changes:
                ab = int(spec.act_bits)
                require(ab in (4, 8),
                        f"decode_always_a16 supports only 4-bit or 8-bit activation contracts, got act_bits={ab} for {fmt}")
                act_bits_by_key[name, fmt] = ab
                if ab == 4:
                    up_spec = spec_for("FP8_E4M3")
                    up_key = (up_spec.activation_contract or up_spec.activation_quantize_dequantize, up_spec.act_bits,
                              up_spec.act_group_size, up_spec.static_activation_contract, None)
                    upgrades.setdefault(up_key, (up_spec, []))[1].append(fmt)
        contracts[name] = groups
        if upgrades:
            upgrade_contracts[name] = upgrades
    totals, a16_totals, a8_totals, seen = {}, {}, {}, {}
    if decode_always_a16:
        require(isinstance(completion_mask, torch.Tensor) and completion_mask.dtype == torch.bool
                and tuple(completion_mask.shape) == tuple(fit_ids.shape),
                "decode_always_a16 requires a bool completion_mask matching fit_ids.shape")
        if structures:
            bad_routed = sorted(
                n for n, groups in contracts.items()
                if structures.get(n) == "routed_moe" and any(k is not None for k in groups)
            )
            require(not bad_routed,
                    f"decode_always_a16 cannot mask activation-quantized routed_moe without per-token route indices: {bad_routed[:3]}")

    thresholds = dict(early_stop_bounds or {})
    require(all(n in unrouted and f in menus.get(n, ()) for n, f in thresholds.keys() - renders.keys())
            and all(type(v) in (int, float) and isfinite(v) and v >= 0 for v in thresholds.values()),
            "invalid Stage 1 early-stop threshold")
    stopped = {}
    require(not thresholds or shard is None and parts is None, "a bounded Stage 1 run splits by unit, not by sequence")
    rows_of = range(len(fit_ids)) if shard is None else shard
    require(len(rows_of) == len(fit_ids), "a B2 shard names one global row per sequence")
    require(sequence_rows is None or not thresholds and (shard is not None or sequence_rows.sequences == len(fit_ids))
            and sequence_rows.probes == probes,
            "per-sequence B2 rows need every window of the draw")
    if sequence_rows is not None:
        sequence_rows.bind(fit_ids.device)
    bound = masks = None
    if shard is not None or parts is not None:
        require(type(identity) is str and identity, "B2 shards need the identity of their draw and wave")
        bound = codec.sha256([identity, policy, decode_always_a16, sorted(unrouted & menus.keys()), sorted(unscored & menus.keys()),
                              [[n, (structures or {}).get(n), (rank_k or {}).get(n)] for n in sorted(menus)]])
        masks = tuple(codec.sha256(row) for row in completion_mask.tolist()) if decode_always_a16 else ()
    seq_z_by_bits, fresh = {}, []

    def tally(table, key, n, term):
        if shard is None:
            table[key] = table.get(key, 0) + term
        else:
            fresh.append((table, key, rows_of[n], term))

    def flush():
        """Read a window group's terms in one transfer."""
        if fresh:
            for (table, key, n, _), value in zip(fresh, torch.stack([term for *_, term in fresh]).tolist(), strict=True):
                table.setdefault(key, []).append((n, value))
            fresh.clear()

    pre = [s.pre_down_expert for s in (swiglu or {}).values() if s.pre_down_expert is not None]

    def gate_inputs(window, n):
        from .grouped_experts import expert_rows

        taps = {name: (w, grad) for names, _, weights, grad in window for name, w in zip(names, weights)}
        if pre:
            # The verified CPU trace uses the same stable (slot, token) order as both expert forwards.
            ids, routing = _stage1_route_at(route_trace, n)
            require(routing is not None, "pre-down SwiGLU needs routing weights")
            _, pairs, ends, _ = expert_rows(ids, max(pre) + 1)
            offsets = [0, *ends.tolist()]
            routed = routing.flatten()[pairs].to(fit_ids.device).view(-1, 1)
        inputs = {}
        for name, (up, down, limit, expert) in swiglu.items():
            if name not in taps:
                continue
            require(up in taps and down in taps, f"incomplete SwiGLU taps for {name}")
            route = None if expert is None else routed[offsets[expert]:offsets[expert + 1]]
            require(route is None or len(route) == taps[down][1].shape[1], f"wrong SwiGLU route count for {name}")
            biases = tuple(getattr(dense.get(k), "bias", None) for k in (name, up))
            inputs[name] = taps[up][0], *taps[down], route, limit, biases
        return inputs

    def accumulate(windows, start):
        deltas, uses, visits = {}, defaultdict(int), defaultdict(list)
        gates = defaultdict(list)
        for n, window in enumerate(windows, start):
            pairs = gate_inputs(window, n) if swiglu else {}
            for names, x, weights, gradient in window:
                if len(names) == 1 and structures and structures.get(names[0]) == "embedding":
                    name, = names
                    weight, = weights
                    ids = x.reshape(-1)
                    seen[name] = seen.get(name, 0) + gradient.any()
                    grad = gradient.float().reshape(probes, -1)
                    source = weight.index_select(0, ids).float()
                    for fmt in menus[name]:
                        key = name, fmt
                        if is_raw_embedding_format(fmt):
                            totals[key] = grad.new_zeros(()) if shard is None else []
                        else:
                            delta = renders[key].index_select(0, ids).float() - source
                            z = grad @ delta.flatten()
                            tally(totals, key, n, z.double().square().sum() / (2 * probes))
                            if sequence_rows is not None:
                                sequence_rows.add(key, rows_of[n], z)
                    continue
                parts = (gradient,) if grouped.get(names[0]) else gradient.split([w.shape[0] for w in weights], -1)
                for name, w, g in zip(names, weights, parts, strict=True):
                    if name not in menus:  # Unrequested sibling of a packed projection.
                        continue
                    require(name not in unrouted, "trace-unrouted owner received a gradient")
                    if name in pairs:
                        gates[name, w].append((*pairs[name], g.any()))
                    else:
                        seen[name] = seen.get(name, 0) + g.any()
                    if contracts[name] or name in pairs:
                        visits[name, w].append((g.squeeze(0), x, n))
                        uses[x] += 1

        for (name, weight), active in visits.items():
            scaled = not grouped.get(name) and list(contracts[name]) == [None]
            mask_active = decode_always_a16 and any(k is not None for k in contracts[name])
            samples = [
                (g, x, x.reshape(-1, x.shape[-1]).float(), deltas.setdefault(x, {}),
                 completion_mask[n] if mask_active else None)
                for g, x, n in active
            ]
            k = rank_k[name] if rank_k is not None else None
            up = upgrade_contracts.get(name) if mask_active else None
            paired = gates.get((name, weight))
            if len(samples) == 1 and not paired:
                g, x, rows, dx, dmask = samples[0]
                scores = [_projection_scores(name, weight, g, x, rows, renders, contracts[name], maxima,
                                             deltas=dx, groups=grouped.get(name), rank_k=k, decode_mask=dmask,
                                             return_parts=mask_active, upgrade_contracts=up)]
                del rows, dx
            else:
                scores = _projection_batch(name, weight, samples, renders, contracts[name], maxima, k, grouped.get(name),
                                           return_parts=mask_active, upgrade_contracts=up, gates=paired)
            for *_, active_gate in paired or ():
                seen[name] = seen.get(name, 0) + active_gate
            for (g, x, n), entry in zip(active, scores, strict=True):
                values, w_values, up_values = entry if mask_active else (entry, None, None)
                scales = dict(zip(values, scale_row_batch(g, x, [renders[name, fmt] for fmt in values], probes,
                                                          STAGE1_TILE_ELEMENTS))) if scaled and sequence_rows is not None else {}
                for fmt, z in values.items():
                    key = name, fmt
                    tally(totals, key, n, z.double().square().sum() / (2 * probes))
                    if mask_active and key in act_bits_by_key:
                        w_z = w_values[fmt]
                        tally(a16_totals, key, n, w_z.double().square().sum() / (2 * probes))
                        up_z = up_values[fmt] if (up_values is not None and fmt in up_values) else None
                        if up_z is not None:
                            tally(a8_totals, key, n, up_z.double().square().sum() / (2 * probes))
                        if sequence_rows is not None:
                            ab = act_bits_by_key[key]
                            by_bits = seq_z_by_bits.setdefault(key, {})
                            raw_slot = by_bits.setdefault(ab, {})
                            row = rows_of[n]
                            require(row not in raw_slot, f"{key}: sequence {row} visits twice")
                            raw_slot[row] = z.double().reshape(probes)
                            by_bits.setdefault(A16_BITS, {})[row] = w_z.double().reshape(probes)
                            if up_z is not None:
                                by_bits.setdefault(8, {})[row] = up_z.double().reshape(probes)
                    elif sequence_rows is not None:
                        sequence_rows.add(key, rows_of[n], z, scales.get(fmt))
                uses[x] -= 1
                if not uses[x]:
                    del deltas[x]
            del samples

    def _envelope_choice(key, raw_val):
        ab = act_bits_by_key.get(key)
        if ab is None:
            return raw_val, None
        require(key in a16_totals, f"{key}: missing paired A16 loss for decode_always_a16 envelope")
        losses = {ab: raw_val, A16_BITS: float(a16_totals[key])}
        if ab == 4:
            require(key in a8_totals, f"{key}: missing paired A8 upgrade loss for decode_always_a16 envelope")
            losses[8] = float(a8_totals[key])
        env_val = monotonic_activation_losses(
            losses, a16_bits=A16_BITS, require_a16=True, executable_bits=CONTRACT_EXECUTABLE_ACT_BITS,
        )[ab]
        winners = [bits for bits in sorted(losses) if losses[bits] == env_val]
        require(bool(winners), f"{key}: envelope price {env_val!r} does not match any candidate precision")
        return env_val, winners[0]

    completed = 0
    # Do not score past a possible stopping boundary or read into the next reverse call.
    for group in batched(windows, 1 if thresholds else batch):
        accumulate(group, completed)
        flush()
        completed += len(group)
        del group
        if thresholds and completed < len(fit_ids):
            keys = [key for key in thresholds if key in totals]
            partial = torch.stack([totals[key] for key in keys]).tolist() if keys else ()
            for (name, fmt), raw_value in zip(keys, partial, strict=True):
                value = _envelope_choice((name, fmt), raw_value)[0] if decode_always_a16 else raw_value
                require(isfinite(value), "nonfinite partial B2")
                lower = nextafter(value, -inf)
                if lower > thresholds[name, fmt]:
                    stopped[name, fmt] = dict(status="early_stopped_lower_bound", cost_source="early_stopped_lower_bound",
                                              b2_lower_bound=lower, completed_windows=completed, total_windows=len(fit_ids))
                    del thresholds[name, fmt]
                    for key, (_, active) in list(contracts[name].items()):
                        if fmt in active:
                            active.remove(fmt)
                            if not active:
                                del contracts[name][key]
                            break
                    if name in upgrade_contracts:
                        for up_key, (_, up_active) in list(upgrade_contracts[name].items()):
                            if fmt in up_active:
                                up_active.remove(fmt)
                                if not up_active:
                                    del upgrade_contracts[name][up_key]
                                break
    if parts is None and (early_stop_bounds or sequence_rows is not None or shard is not None):
        require(completed == len(fit_ids), "incomplete Stage 1 window schedule")
    roster = frozenset((name, fmt) for name, menu in menus.items() for fmt in menu)
    if parts is None:
        seen = {name: int(count) for name, count in _host_scalars(seen).items()}
    else:
        require(not completed and shard is None, "joined B2 shards take no windows")
        raw = frozenset((n, f) for n, f in roster if (structures or {}).get(n) == "embedding" and is_raw_embedding_format(f))
        totals, a16_totals, a8_totals, seen, seq_z_by_bits = _join_b2(
            parts, len(fit_ids), probes, roster, units=menus, act_bits=act_bits_by_key, raw=raw, identity=bound, masks=masks,
            keep_rows=sequence_rows is not None, visits=dict.fromkeys(dense.keys() & menus.keys(), rows_of) | {
                n: rows for n, rows in (visits or {}).items() if n in menus})
        if sequence_rows is not None:
            sequence_rows.merge([part.sequence_rows for part in parts])
    require(unrouted.isdisjoint(seen) and not any(n in unrouted for n, _ in totals),
            "trace-unrouted owner received a gradient")
    if shard is not None:
        return B2Part(shard, probes, roster, dict(total=totals, a16=a16_totals, a8=a8_totals), seen, seq_z_by_bits, sequence_rows,
                      bound, masks)
    result = _host_scalars(totals) if parts is None else totals
    if decode_always_a16:
        for key in list(result):
            if key in act_bits_by_key and key not in stopped:
                env_val, winner_bits = _envelope_choice(key, result[key])
                result[key] = env_val
                if sequence_rows is not None and winner_bits is not None:
                    winning_rows = seq_z_by_bits.get(key, {}).get(winner_bits)
                    require(winning_rows is not None,
                            f"{key}: missing sequence rows for winning envelope precision A{winner_bits}")
                    winning_rows = {n: row.to(fit_ids.device) for n, row in winning_rows.items()}
                    for seq_idx in sorted(winning_rows):
                        sequence_rows.add(key, seq_idx, winning_rows[seq_idx])
                    replayed = ordered_sum(
                        (winning_rows[seq_idx].square().sum() / (2 * probes)).item()
                        for seq_idx in sorted(winning_rows)
                    )
                    require(replayed == env_val,
                            f"{key}: sequence_rows replay ({replayed!r}) differs from guarded B2 ({env_val!r})")
    # Unrouted experts carry seen[name] == 0 and raw b2 == 0.0 as a sentinel; price assembly
    # (assemble_pqx_prices) applies the beta=0.15 uniform + layer-median sensitivity prior and
    # refuses unpriored zero prices when visit/prior provenance is absent.
    for name in unrouted.intersection(menus):
        seen[name] = 0
        result.update(((name, fmt), 0.0) for fmt in menus[name])
    if sequence_rows is not None:  # Explicit zero rows for every priced key that no window visited.
        for key in result.keys() - sequence_rows._z.keys():
            require(result[key] == 0.0, f"{key}: a priced key with B2 has no sequence rows")
            sequence_rows.mark_zero(key)
    missing = set(renders) - result.keys()
    require(not missing, f"priced owners received no gradient: {sorted(missing)[:3]}")
    inactive = [n for n, count in seen.items() if not count and n not in unrouted | unscored]
    require(not inactive, f"priced owners have no nonzero cotangent: {inactive[:3]}")
    require(not any(seen.get(n) for n in unscored), "a causally unscored expert received a nonzero cotangent")
    require(all(isfinite(v) for v in result.values()), "nonfinite B2")
    return result | stopped, dict(seen)


def stage1_quantizers(block_menus, structures):
    """``(static formats, quantizer)`` of each Stage 1 block: only a format with a static activation contract binds.

    Every candidate name is resolved through its family, so an unknown or malformed name fails here."""
    from .joint_served_activation import bind_joint_served_quantizer, static_activation_contract_for

    static = {name: {fmt for fmt in menu if static_activation_contract_for(fmt, structure=structures[name])}
              for name, menu in block_menus.items()}
    return static, {name: bind_joint_served_quantizer({name: fmts}, context="PACT Stage 1 B2",
                                                      structure_by_qname=structures) for name, fmts in static.items()}


def campaign_capture_guard(device):
    """Split CPU cgroup and CUDA device envelopes for capture stages."""
    import math
    import torch
    from .memory_management import (
        CaptureMemoryGuard,
        DEFAULT_HOST_FLOOR_BYTES,
        allocator_device,
        enforce_device_envelope,
    )

    target = torch.device(device)
    if target.type != "cuda":
        return CaptureMemoryGuard(target)
    from .hardware_tiers import capability
    unified, total = capability(target)[1:]
    # A unified pool holds the host floor. A discrete device keeps only a fraction back.
    reserve = max(DEFAULT_HOST_FLOOR_BYTES + CaptureMemoryGuard.MARGIN_BYTES, total // 8) if unified else total // 8
    device_bytes = total - reserve
    require(device_bytes > 0, "CUDA device memory too small for capture guard reserve")
    tighter_existing = False
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if callable(get_fraction):
        existing = float(get_fraction(allocator_device(target)))
        if math.isfinite(existing) and 0.0 <= existing < 1.0:
            existing_bytes = math.floor(existing * total)
            require(existing_bytes > 0, "existing CUDA allocator envelope is too small for capture")
            if existing_bytes <= device_bytes:
                device_bytes = existing_bytes
                tighter_existing = True
    guard = CaptureMemoryGuard(target, device_bytes=device_bytes)
    if not tighter_existing:
        enforce_device_envelope(target, device_bytes, where="PACT campaign capture")
    return guard


def native_teacher(plan, spec, base, output, *, device="cuda", source_authentication=None, resource_check=None,
                   prefetch_headroom=None, load=None, reload=False, scope=None):
    """The pinned source teacher. ``load`` defaults to the resident source loader.

    A ``reload`` re-authenticates the source without writing a second digest receipt.
    """
    import os
    import torch
    from .checkpoint_read_scope import require_single_checkpoint_config
    from .dev_mode import CERTIFIED_VALUE, DEV_MODE_ENV
    from .model_profiles import detect_profile
    from .ngram_source import open_replica, table_patterns
    from .pact_campaign_io import INDEX, loader_inventory, readonly_files
    from .pact_campaign_offload import bind_shared_view
    from .pact_campaign_wire import campaign_source
    from .streaming_model import load_resident_source_model
    from .tessera_calibration_cache import CaptureSourceAuthentication

    load = load or partial(load_resident_source_model, prefetch_headroom=prefetch_headroom)
    source = Path(plan["model"])
    pqx = plan.get("lane") == "pqx"
    if pqx:
        files = read_pin(base, spec["source_files"])
        require(files and set(files) == {path.name for path in source.glob("*.safetensors")},
                "PQX teacher differs from the pinned checkpoint inventory")
        require(os.path.lexists(source / INDEX) == (plan["index_sha256"] is not None), "PQX checkpoint index differs")
        readonly_files(source / name for name in set(files) | {"config.json"} | ({INDEX} if plan["index_sha256"] else set()))
    else:
        loader_inventory(source, readonly=True)
    target = torch.device(device)
    with ExitStack() as local:
        owner = source_authentication
        if owner is None:
            identity = (dict(files=files, config_sha256=plan["config_sha256"]) if pqx else
                        campaign_source(plan, spec, base, output, receipt=not reload))
            source_files = identity["files"]
            config_sha256 = identity.get("config_sha256") or plan.get("config_sha256")
            index_sha256 = (plan["index_sha256"] if "index_sha256" in plan
                            else identity.get("auxiliary_sha256", {}).get(INDEX))
            pinned = bool(source_files or config_sha256 is not None or "index_sha256" in plan)
            if pinned:
                require(bool(source_files) and bool(config_sha256),
                        "pinned campaign teacher requires verified source_files and config_sha256")
                producer = dict(
                    files=dict(source_files),
                    config_sha256=config_sha256,
                    auxiliary_sha256={INDEX: index_sha256} if index_sha256 is not None else {},
                )
            else:
                producer = dict(identity)
            lifetime = local if scope is None else scope
            lifetime.enter_context(patch.dict(os.environ, {DEV_MODE_ENV: CERTIFIED_VALUE}))
            owner = lifetime.enter_context(CaptureSourceAuthentication.recording(
                source, producer, resource_check=resource_check, release_read_pages=True,
                closed_roster=pinned))
        else:
            source_files = read_pin(base, spec["source_files"])
            if "index_sha256" in plan and plan["index_sha256"] is None:
                require(not os.path.lexists(source / INDEX) and not owner.authorizes(source / INDEX),
                        "unexpected checkpoint index outside pinned campaign inventory")

        config = owner.read_json(source / "config.json")
        require_single_checkpoint_config(config)
        profile = detect_profile(str(source), config=config)
        patterns = table_patterns(plan.get("file_backed_tables"), config, profile)
        if shared := plan["shared_files"]:
            require(getattr(profile, "trust_remote_code", True) is False
                    and (patterns is not None or getattr(profile, "file_backed_embedding", None)),
                    "offloaded teacher requires a native-only profile with file-backed row loading")
            directories = {str(Path(row["source"]).parent) for row in shared["files"].values()}
            directory, = directories
            replica = Path(directory)
            readonly_files([replica / "ngram.index.json", replica / "row-binding.json"])
            mapping, binding = open_replica(source, replica, source_authentication=owner, file_backed_tables=patterns)
            require(binding == shared["row_binding"] and mapping == shared["weight_map"],
                    "native replica differs from authenticated index or binding")
            bind_shared_view(shared, replica, mapping, replica_binding=binding)

        check = resource_check or campaign_capture_guard(target).check
        if source_authentication is None and owner.resource_check is None:
            owner.resource_check = check
        with patch.dict(os.environ):
            os.environ.pop("PRISMAQUANT_NGRAM_DIR", None)
            if shared:
                os.environ["PRISMAQUANT_NGRAM_DIR"] = directory
            model = load(str(source), device=target, dtype=torch.bfloat16,
                offload_folder=str(output / "source"), resource_check=check,
                source_authentication=owner, file_backed_tables=patterns,
                replica_binding=shared["row_binding"] if shared else None,
                attn_implementation="eager").eval().requires_grad_(False)
        # The expert backend is a campaign property: routes, Hessians and Stage 1 run the same forward.
        from . import grouped_experts
        from .io_engine import ENGINE
        from .pact_campaign_io import campaign_experts
        from .row_embedding import RowEmbedding
        if campaign_experts(plan)[0] == grouped_experts.IMPLEMENTATION:
            grouped_experts.use(model)
        if target.type == "cuda" and ENGINE.width > 1:
            # A row lookup reads its shards at the same time on the shared I/O pool; the rows do not change.
            for table in model.modules():
                if isinstance(table, RowEmbedding):
                    table.forward = partial(table.forward, submit_read=ENGINE.submit)
        if shared:
            tables = [table for table in model.modules() if isinstance(table, RowEmbedding)]
            require(tables and all(table.weight.untyped_storage().nbytes() == 0 for table in tables)
                    and set().union(*(table.tensor_names for table in tables)) == shared["weight_map"].keys()
                    and model._prismaquant_ngram_source["content_sha256"] == shared["row_binding"]["content_sha256"],
                    "native teacher did not load the pinned file-backed table")
        profile.prepare_teacher_model(model)
        return model, profile, source_files


def streamed_teacher(plan, spec, base, output, scope, *, device, resource_check, resource_probe, source_authentication=None,
                     reload=False):
    """Stage 1's teacher: the head resident and one decoder layer installed at a time (no R1 limit).

    Returns ``(model, profile, source_files, install, release, attest, window, inflight)``; ``scope`` owns the stream.
    """
    from .streaming_model import streamed_source_model
    hooks = []

    def load(path, **kwargs):
        model, *rest = scope.enter_context(streamed_source_model(path, resource_probe=resource_probe, **kwargs))
        hooks.extend(rest)
        return model
    return (*native_teacher(plan, spec, base, output, device=device, resource_check=resource_check,
                            load=load, scope=scope, source_authentication=source_authentication, reload=reload), *hooks)


@contextmanager
def capture_teacher(plan, spec, base, output, guard, *, source_authentication=None, force_streamed=False):
    """Use the Stage 1 source window when the BF16 teacher already exceeds the capture budget."""
    from .memory_management import reserve_allocation, release_streamed_anchor_allocator_cache

    options = dict(device=guard.device, source_authentication=source_authentication, resource_check=guard.check)
    size = 2 * plan.get("total_unique_params", 0)
    if not force_streamed and (not size or reserve_allocation(guard.reservation_probe(), "resident teacher", device_bytes=size)):
        model, profile, _ = native_teacher(plan, spec, base, output, **options, prefetch_headroom=(
            lambda: min(guard.headroom_bytes(), guard.device_headroom_bytes())) if guard.device.type == "cuda" else None)
        yield model, profile, None
        return

    with ExitStack() as scope:
        model, profile, _, install, release, attest, window, inflight = streamed_teacher(
            plan, spec, base, output, scope, **options, resource_probe=guard.reservation_probe)

        @contextmanager
        def stream(index, ahead=None, workspace=None):
            if ahead is not None and workspace:
                device, host = window
                if not reserve_allocation(guard.reservation_probe(), "fit source prefetch",
                        cpu_bytes=host + workspace["cpu_bytes"], device_bytes=device + workspace["device_bytes"]):
                    ahead = None
            install(index, ahead)
            try:
                yield
            finally:
                release(index)
                release_streamed_anchor_allocator_cache(guard.device)

        stream.inflight = inflight
        yield model, profile, stream
        model._prismaquant_resident_source_initialization = attest()


def _stream_decoder(model, groups, stream, observe=None):
    """Run the native decoder once per group. ``observe(j, layer)`` follows group ``j``. One layer stays installed."""
    from .layer_major import layer_calls, verify_boundary
    from .layer_streaming import _get_layer_list

    verify_boundary(model, groups[0][0])
    hidden, calls = zip(*(layer_calls(model, tokens) for tokens in groups), strict=True)
    hidden = list(hidden)
    layers = _get_layer_list(model)[1]
    for i, layer in enumerate(layers):
        with stream(i, i + 1 if i + 1 < len(layers) else None):
            for j, tokens in enumerate(groups):
                args, kwargs = calls[j][i]
                hidden[j] = decoder_output(layer, hidden[j], args, kwargs, len(tokens))
                calls[j][i] = None
                if observe:
                    observe(j, i)
    return hidden


def prefetch_teacher_chunks(stream, teacher, shape, sizes, header, digest):
    """Read and hash one teacher chunk ahead on the wire reader's single worker."""
    import os
    import torch
    from .pact_campaign_wire import _prefetch_chunks

    digest.update(header)
    offset = len(header)
    dtype = getattr(torch, teacher.get("dtype", "float64"))

    def read(size):
        nonlocal offset
        ref = torch.empty((size, shape[1]), dtype=dtype, device="cpu")
        raw = ref.view(torch.uint8).numpy().data
        # A bare FP64 pin exposes the consumed position even while the next read runs.
        count = stream.readinto(raw) if "shape" in teacher else os.preadv(stream.fileno(), [raw], offset)
        require(count == raw.nbytes, "short teacher window")
        digest.update(raw)
        offset += count
        return ref

    return _prefetch_chunks(sizes[:-1], read, "cpu")


def streamed_gate(plan, spec, base, output, gate_ids, *, device):
    """Yield the native head inputs, projection and separate greedy draw in gate order."""
    import torch
    from .layer_major import tail_logits
    from .memory_management import reserve_allocation
    from .pact_campaign_io import campaign_experts

    guard = campaign_capture_guard(device)
    with capture_teacher(plan, spec, base, output, guard, force_streamed=True) as (model, profile, stream), torch.no_grad():
        backend, batch = campaign_experts(plan)
        modules = {profile.live_to_recipe_name(k): m for k, m in model.named_modules()}
        stacks = set(plan.get("stacks", ())) | {k for k, m in modules.items() if getattr(m, "has_gate", None) is not None}
        for name in stacks:
            config = getattr(modules[name], "config", None)
            if backend == "eager" and getattr(config, "_experts_implementation", None):
                config._experts_implementation = backend
            require((getattr(config, "_experts_implementation", None) or "eager") == backend,
                    "different streamed teacher expert backend")
        groups = gate_ids.to(device=device, dtype=torch.long).split(batch)
        hidden = _stream_decoder(model, groups, stream)
        head = model.get_submodule(profile.live_output_head_name())
        project = head.forward
        config = getattr(model.config, "text_config", model.config)

        def reserve(size):
            return reserve_allocation(guard.reservation_probe(), "streamed teacher head cast", device_bytes=size)

        cache = getattr(head, "fp32_weight_cache", None)
        with cache(reserve=reserve) if cache else nullcontext():
            for tokens, state in zip(groups, hidden, strict=True):
                inputs = []

                def sample(x):
                    inputs.append(x)
                    return project(x[:, -1:])

                with patch.object(head, "forward", sample):
                    logits = tail_logits(model, tokens, state)
                require(len(inputs) == 1 and inputs[0].shape[:2] == tokens.shape
                        and logits.shape == (len(tokens), 1, config.vocab_size), "invalid native teacher head")
                for x, last in zip(inputs[0], logits[:, 0], strict=True):
                    yield x, project, last


def capture_routes(model, stacks, splits, *, batch=1, stream=None, peers=()):
    """Capture the indices and weights received by the native experts, ``batch`` sequences per forward.

    The batch is a campaign property, as the expert backend is: a router GEMM over more rows may round differently.
    ``peers`` holds more ``(model, stacks, stream, device)`` replicas. Each runs whole batches of the same draw.
    """
    import torch

    packed = {}
    for split, windows in splits.items():
        groups, everyone = windows.split(batch), [(model, stacks, stream, windows.device), *peers]
        devices = check_replicas([m for m, *_ in everyone], [device for *_, device in everyone])
        require(not peers or all(held.keys() == stacks.keys() and set(held.values()) <= set(m.modules())
                                 for m, held, *_ in everyone), "route replicas differ in their expert stacks")
        replicas = [(*r[:-1], device) for r, device in zip(everyone, devices, strict=True)][:len(groups)]
        count, stop = len(replicas), ReplicaStop()
        shards = list(replica_windows(partial(_route_groups, stop), [groups[r::count] for r in range(count)], replicas,
                                      devices[:count], stop=stop))
        draws = defaultdict(list)
        for j, tokens in enumerate(groups):
            taken = shards[j % count][j // count]
            require(taken.keys() == stacks.keys(), "native forward missed a routed stack")
            for layer, (ids, weights) in taken.items():
                require(ids.ndim == 2 and ids.shape[0] == tokens.numel(), "invalid native route shape")
                for key, value in (("topk_ids", ids), ("topk_weights", weights)):
                    draws[f"{split}.layers.{layer}.{key}"].extend(value.view(len(tokens), -1, value.shape[-1]))
        packed.update({key: torch.stack(rows) for key, rows in draws.items()})
    return packed


def _route_groups(stop, replica, groups):
    """The ``{layer: (ids, weights)}`` of each group on one replica, on the host."""
    import torch

    model, stacks, stream, device = replica
    groups, taken, received = [tokens.to(device) for tokens in groups], [{} for _ in groups], {}
    with ExitStack() as handles, torch.no_grad():
        # All routes precede the head. Keep the native tail without the unused vocabulary projection.
        if (head := getattr(model, "lm_head", None)) is not None:
            def skip_head(*args, **kwargs):
                x, = args or tuple(kwargs.values())
                return x[..., :1]
            handles.enter_context(patch.object(head, "forward", skip_head))

        def tap(layer, _module, args):
            _, ids, weights = args
            require(layer not in received and ids.shape == weights.shape, "duplicate or incomplete expert draw")
            received[layer] = (ids.detach().cpu(), weights.detach().cpu())

        def collect(j, expected):
            stop.check()
            require(received.keys() == expected, "native forward missed a routed stack")
            taken[j].update(received)
            received.clear()

        for layer, module in stacks.items():
            handles.enter_context(module.register_forward_pre_hook(partial(tap, layer)))
        if stream is None:
            for j, tokens in enumerate(groups):
                model(input_ids=tokens, use_cache=False)
                collect(j, stacks.keys())
        else:
            _stream_decoder(model, groups, stream, lambda j, i: collect(j, {i} if i in stacks else set()))
    return taken


def source_activation_scales(plan, block, scales, device, *, campaign):
    import torch
    from tessera.fused import shared_input_global_scale
    from tessera.serving_parts import source_input_scale_key
    from .pact_campaign_io import runtime_command

    groups = defaultdict(dict)
    for name in block["members"]:
        unit = plan["expert_units"].get(name)
        tensor = unit["tensor"] if unit else plan["source_keys"][name]
        groups[unit["group"] if unit else block["module"]][name] = source_input_scale_key(tensor)
    scales_by_group = {}
    for group, members in groups.items():
        keys = list(dict.fromkeys(members.values()))
        raw = torch.stack([scales[k].reshape(()) for k in keys]).float()
        require(bool((torch.isfinite(raw) & (raw > 0)).all()), "invalid source activation scale")
        scales_by_group[group] = raw.tolist()
        if block["module"] not in plan["stacks"]:
            return dict.fromkeys(members, shared_input_global_scale(raw.tolist(), keys))
    receipt = runtime_command(["-m", "tools.pact_runtime_scales"],
                              dict(groups=scales_by_group, device=str(device), block=block, plan_sha256=codec.sha256(plan),
                                   campaign=campaign))
    require(receipt.keys() == groups.keys(), "incomplete routed scale receipt")
    return {member: receipt[group] for group, members in groups.items() for member in members}


def _require_tappable_experts(stacks):
    """Refuse before any sweep when a priced expert stack runs a backend no tap observes.

    A dispatching experts class (``use_experts_implementation``) runs its own
    forward only for the eager backend; a grouped or batched backend never calls
    ``F.linear``, so its taps would refuse only after a whole sweep. ``prismaquant_grouped`` has its own tap.
    """
    for module, _, layer in stacks.values():
        backend = getattr(getattr(module, "config", None), "_experts_implementation", None)
        require(not hasattr(type(module).forward, "__wrapped__") or backend in (None, "eager", "prismaquant_grouped"),
                f"layer {layer} experts run the {backend} backend, which no Stage 1 tap can observe")


def _stage1_routes(plan, spec, base, output, fit, layers):
    from safetensors import safe_open

    ref = captured_trace(plan, spec, base)
    traces = {}
    with pinned_snapshot(pin(base, ref).path, ref["sha256"], "routing trace", output) as path:
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            for layer in layers:
                prefix = f"fit.layers.{layer}."
                trace = {k: handle.get_tensor(prefix + k).clone()
                         for k in ("topk_ids", "topk_weights") if prefix + k in keys}
                require(trace["topk_ids"].shape[:2] == fit.shape, "routing trace shape differs")
                traces[layer] = trace
    return traces


def _stage1_route_at(trace, sequences):
    """The routes of one sequence, or of a range of sequences in one forward, as (tokens, top-k) rows."""
    sequences = slice(sequences.start, sequences.stop) if isinstance(sequences, range) else sequences
    ids = trace["topk_ids"][sequences].reshape(-1, trace["topk_ids"].shape[-1])
    return ids, trace["topk_weights"][sequences].reshape(ids.shape) if "topk_weights" in trace else None


def _stage1_taps(dense, stacks, traces, batches, device):
    """Keep one layer's verified route inputs and split indices across its reverse waves."""
    from .grouped_experts import active

    packed = {group: [] for group in batches}
    for module, groups, layer in stacks:
        trace = traces[layer]
        grouped = active(module)
        if not grouped:
            trace = {key: value.to(device) for key, value in trace.items()}
        for sequences in batches:
            routes = (_GroupRoutes(trace, sequences, len(module.gate_up_proj), device) if grouped
                      else partial(_stage1_route_at, trace, sequences))
            packed[sequences].append((module, groups, routes))
    return lambda sequences, observe: projection_taps(dense, packed[sequences], observe)


def _stage1_saved_activations(config, first_layer, tokens, streams):
    depth = config.num_hidden_layers - first_layer
    if depth <= 0:
        return 0
    hidden = config.hidden_size
    heads = getattr(config, "num_attention_heads", 0)
    head_dim = getattr(config, "qk_head_dim", None) or getattr(config, "head_dim", None) or hidden // max(heads, 1)
    layer_types = getattr(config, "layer_types", ()) or ()
    linear = layer_types[first_layer:config.num_hidden_layers].count("linear_attention")

    # Frozen blocks still save residual, norm, gate, and routed expert activations.
    mlp = (getattr(config, "intermediate_size", 0) or 0) + (getattr(config, "shared_expert_intermediate_size", 0) or 0)
    routed = getattr(config, "num_experts_per_tok", 0) or 0
    moe = getattr(config, "moe_intermediate_size", 0) or 0
    experts = getattr(config, "num_experts", None) or getattr(config, "n_routed_experts", 0) or 0
    block = depth * tokens * (4 * hidden + 4 * mlp + routed * (hidden + 4 * moe + 4) + 2 * experts)
    # Eager attention keeps Q/K/V, gate rows and both softmax dtypes.
    attention = (depth - linear) * heads * tokens * (8 * head_dim + 2 * tokens)
    if linear:
        # Charge the eager delta rule's padded rows, triangular work, and recurrent states.
        chunk = 64
        chunks = (tokens + chunk - 1) // chunk
        key, value = config.linear_key_head_dim, config.linear_value_head_dim
        attention += linear * config.linear_num_value_heads * chunks * (
            chunk * (12 * (key + value) + 8 * chunk) + 2 * key * value)
    # Save two BF16 rows and an FP32 norm row per hyper-connection.
    # Charge both residuals per decoder layer and the mixer before the output head.
    branches = streams if streams > 1 else 0
    hyper = (2 * depth + 1) * tokens * branches * (2 * hidden + 4)
    hyper += (2 * depth + 1) * tokens * getattr(config, "hc_lowrank", 0)
    return 4 * (block + attention + hyper) + depth * sum(auxiliary_bytes(config, tokens, streams))


def _stage1_layer_bytes(config, layer, tokens, width, dense, stacks, traces, probes, boundary, batch=1, streams=None,
                        swiglu=None):
    """Charge one call of a layer recompute with its taps and the probe cotangents on both sides."""
    if layer == -1:
        # Prelude, incoming probes and their read ahead, tapped gradients and FP32 lookup rows.
        return batch * ((4 * probes + 3) * boundary + tokens * (4 * config.hidden_size * (3 * probes + 5) + 8))
    tapped = sum(module.out_features for module in dense.values()) + sum(
        traces[at]["topk_ids"].shape[-1] * sum(getattr(module, parent).shape[-2] for parent in groups)
        for module, groups, at in stacks)
    head = 9 * config.vocab_size if layer == config.num_hidden_layers else 0
    if streams is None:
        from .model_profiles import profile_from_config
        streams = profile_from_config(config).hidden_streams(config)
    saved = _stage1_saved_activations(config, layer, tokens, streams) - _stage1_saved_activations(config, layer + 1, tokens, streams)
    diff, selection = auxiliary_bytes(config, tokens, streams) if not head else (0, 0)
    # Logits and Fisher buffers at the head, input QDQ and deltas, tapped outputs and their cotangents.
    # Rows: the input, its gradient, the cotangents above and below, and one read ahead and one write behind.
    # A call over a batch holds every term once per sequence: attention is quadratic only within a sequence.
    extra = 0
    if swiglu:
        slots = traces[layer]["topk_ids"].shape[-1] if stacks else 1
        # One FP32 down cotangent, the route factors, and one gate tile at a time, even in a sibling's wave.
        rows = tokens * slots
        channels = max([dense[n].out_features for n in swiglu if n in dense] +
                       [m.gate_up_proj.shape[1] // 2 for m, groups, _ in stacks if "gate_up_proj" in groups])
        tile = max(probes * rows, width, min(channels * width, STAGE1_TILE_ELEMENTS))
        extra = 4 * rows * (probes * config.hidden_size + batch) + 32 * tile
    return extra + call_batch(layer, config.num_hidden_layers, batch) * (
        4 * tokens * (head + 12 * width + (1 + probes) * tapped + 4) + saved
        + (4 * probes + 3) * (boundary + diff) + 3 * selection)


def _stage1_sweep_bytes(config, tokens, boundary, batch, recompute, streams=None):
    """The largest charge of the two sweeps. The forward sweep runs every decoder layer at the batch, also the
    layers below the first scored one, with no taps and no cotangents."""
    return max(*recompute.values(), *(_stage1_layer_bytes(config, layer, tokens, 0, {}, [], {}, 0, boundary, batch, streams)
                                      for layer in range(config.num_hidden_layers)))


def _admit_stage1_window(guard, window, recompute, fixed):
    """Check the source window again with the known work, before any layer read."""
    from .memory_management import reserve_allocation

    def reserve(check):
        device, host = window
        if recompute and not reserve_allocation(check, "Stage 1 layer recompute", cpu_bytes=host,
                                                device_bytes=recompute + device):
            return False
        return all(work.beside(device, host).check(check) for work in fixed)

    if isinstance(window, tuple):
        reserve(guard.check)
    else:
        window.admit(guard.check, guard.reservation_probe, reserve)
    return tuple(window)


def _trace_unrouted(stacks, traces):
    absent = set()
    for _, groups, layer in stacks.values():
        present = set(traces[layer]["topk_ids"].unique().tolist())
        for experts in groups.values():
            for expert in experts.keys() - present:
                absent.update(experts[expert])
    return frozenset(absent)


def _unrouted_cells(weights, aliases, root, catalog, identities):
    """Verify the single producer role of each absent expert without reconstructing its weight."""
    if all(map(trellis_lane, aliases)):
        return pqx_wires(weights, aliases, root, catalog, header_only=True)[1]
    if all(map(pqx_format, aliases)):  # A native PQX leaf has no producer role to verify.
        return {name: {fmt: native_cell(weight) for fmt in aliases} for name, weight in weights.items()}
    from tessera.tensor_digest import tensor_identity
    from tessera.unit_artifact import parse_unit_metadata
    from .io_engine import load_file
    from .pact_campaign_io import wire_roles
    from .pact_campaign_wire import _prefetch_chunks

    def read(name):
        role, = wire_roles(catalog[aliases[0]][name])
        def geometry(raw, receipt, staged):
            require(len(raw) == role["blob_bytes"] and receipt["sha256"] == role["blob_sha256"],
                    f"wire differs from native source or cache for {name}")
            return parse_unit_metadata(raw).manifest.geometry, None
        shape, _ = load_file(root / role["file"], role["blob_bytes"], binding=role["blob_sha256"], decode=geometry)
        return name, role, shape

    cells = {}
    with closing(_prefetch_chunks(weights, read, "cpu")) as records:
        for name, role, geometry in records:
            weight = weights[name]
            if name not in identities:
                identities[name] = tensor_identity(weight)
            require(role["identity"]["source"] == identities[name], f"wire differs from native source or cache for {name}")
            require((geometry.rows, geometry.columns) == tuple(weight.shape), "wire geometry differs from native weight")
            path = str(root / role["file"])
            cells[name] = {}
            for fmt in aliases:
                copy, = wire_roles(catalog[fmt][name])
                copy.update(file=path, rel_path=path)
                cells[name][fmt] = dict(shape=list(weight.shape), wire_sha256=role["blob_sha256"])
    return cells


def _causally_unscored(stacks, traces, logit_mask, layers):
    """The routed experts whose every route visit is at a position that no priced logit reads. The head reads each
    position of the top decoder layer alone; below it, causal attention also carries a position to every later logit
    of its row. The B2 check refuses any such expert that receives a nonzero cotangent."""
    logit_mask = logit_mask.cpu()
    reach = logit_mask.flip(1).cumsum(1).flip(1) > 0
    unscored = set()
    for _, groups, layer in stacks.values():
        require(layer < layers, "a routed stack outside the decoder layers")
        routed = traces[layer]["topk_ids"].cpu().reshape(*logit_mask.shape, -1)
        heard = set(routed[logit_mask if layer == layers - 1 else reach].unique().tolist())
        for experts in groups.values():
            for expert, names in experts.items():
                if expert not in heard:
                    unscored.update(names)
    return frozenset(unscored)


def stage1_fit_draw(spec, base, device, plan):
    """The B2 fit tokens and their ``completion_mask`` (None when the file holds none), from one read, bound to the
    Hessian calibration identity and to any on-policy trace manifests."""
    from .tensor_digests import token_ids_int32_sha256

    tensors = read_tensors(base, spec["fit_ids"])
    stored, mask = tensors["input_ids"], tensors.get("completion_mask")  # verified as stored: a cast would hide its dtype
    calibration = read_pin(base, spec["calibration"])
    require(calibration["fit_ids_sha256"] == token_ids_int32_sha256(stored) and calibration["fit_tokens"] == stored.numel(),
            "Hessian and B2 draws differ")
    require_trace_pair(spec, base, plan=plan, fit=stored, fit_mask=mask, calibration=calibration)
    return stored.long().to(device), mask


def _stage1_observation(plan, spec, model, modules, device):
    import os
    import torch
    from .pact_campaign_io import campaign_experts
    from .pact_planning_contracts import NumericClass, check_numeric_class_compat, expected_numeric_class
    from .wire_producer_contract import probed_wire_gpu_arch

    expected = expected_numeric_class(plan, spec)
    image = os.environ.get("PACT_IMAGE_DIGEST")
    if image is None:
        require(expected is None, "missing launcher image for Stage 1 numeric_class")
        return {}
    arch = device.type
    if arch == "cuda":  # The probe reads device zero. This teacher can run on another one.
        arch = probed_wire_gpu_arch(SimpleNamespace(version=torch.version, cuda=SimpleNamespace(
            get_device_capability=lambda _: torch.cuda.get_device_capability(device),
            get_device_properties=lambda _: torch.cuda.get_device_properties(device))))
    backends = {getattr(getattr(modules[name], "config", None), "_experts_implementation", None) or "eager"
                for name in plan["stacks"]}
    require(not backends or backends == {campaign_experts(plan)[0]}, "different Stage 1 expert backend")
    weight = model.get_output_embeddings().weight if hasattr(model, "get_output_embeddings") else next(model.parameters())
    require(weight.device == device, "Stage 1 teacher and fit draw use different devices")
    dtypes = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32", torch.float64: "fp64"}
    dtype = dtypes.get(weight.dtype, str(weight.dtype).removeprefix("torch."))
    observed = NumericClass(arch, dtype, next(iter(backends), "eager"), image)
    if expected is not None:
        check_numeric_class_compat(expected, observed)
    return {"numeric_class": observed.to_dict()}


def _check_hout_token_scope(spec, base, token_scope):
    if "hessian_reference" not in spec:
        return base, {}, 0
    ref_path = pin(base, spec["hessian_reference"]).path.resolve().parent
    reference = read_pin(base, spec["hessian_reference"])
    if "canonical_capture" not in reference and "hout_diags" not in spec:
        return base, {}, 0
    capture = reference["canonical_capture"]
    manifest = read_pin(ref_path, capture)
    if "hout_diags" in spec:
        capture_id = manifest["identity"]
        hout_scope = (capture_id.get("hout_diag_provenance") or {}).get("token_scope", "all")
        require(capture_id.get("hout_diag_sha256") == spec["hout_diags"]["sha256"] and hout_scope == token_scope,
                f"hout_diags token_scope {hout_scope!r} differs from Stage 1 token_scope {token_scope!r}")
    return (pin(ref_path, capture).path.resolve().parent, manifest.get("entries", {}),
            reference.get("load_policy", {}).get("max_file_bytes", 0))


def _stage1_hessians(plan, spec, base, token_scope, names):
    import io
    import torch
    from .pact_campaign_io import pinned_bytes
    from .pact_campaign_wire import _hout_unit, output_head_tensor

    root, entries, bound = _check_hout_token_scope(spec, base, token_scope)
    refs = {}
    if entries:
        head = output_head_tensor(plan)
        for name in names:
            if name == "lm_head" or (head and plan["source_keys"].get(name) == head):
                continue
            unit = _hout_unit(plan, name)
            if unit in entries:
                refs[name] = entries[unit]

    def load(name):
        if name in refs:
            raw = pinned_bytes(root, refs[name])
            data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            return data["hessian"].float().div_(max(int(data["count"]), 1))

    sizes = {n: bound or pin(root, ref).path.stat().st_size for n, ref in refs.items()}
    return load, sizes, {n: ref["sha256"] for n, ref in refs.items()}


def stage1_wires(rosters, base, plan, diags=None):
    """``(root, catalog)`` of each Stage 1 shard, checked against its roster. On the PQX lane only the physical trellis
    formats have producer records; a native leaf (``BF16``, ``FP8_E4M3``) has none and renders from the
    source."""
    from .pqx_spec import NATIVE_LEAF_FORMATS
    from .pact_campaign_wire import stage1_wire_catalog

    native = NATIVE_LEAF_FORMATS if plan.get("lane") == "pqx" else ()
    wires = []
    for sub_spec, _, members, formats in rosters:
        root, catalog = stage1_wire_catalog(sub_spec, base, plan, diags=diags)
        physical = [f for f in formats if f not in native]
        if "unit_formats" in sub_spec:
            requested = sub_spec["unit_formats"]
            require(set(physical) <= catalog.keys(), "wire shard format roster differs")
            require(all(n in catalog[f] for n, menu in requested.items() for f in menu if f not in native),
                    "wire shard member roster differs")
            catalog = {f: {n: catalog[f][n] for n, menu in requested.items() if f in menu} for f in physical}
        else:
            require(catalog.keys() == set(physical), "wire shard format roster differs")
            roster = set(members)
            require(all(units.keys() == roster for units in catalog.values()), "wire shard member roster differs")
        wires.append((root, catalog))
    return wires


def _stage1_visits(stacks, traces):
    """The global fit rows whose routes visit each routed unit."""
    import torch

    visits = {}
    for _, groups, layer in stacks.values():
        ids = traces[layer]["topk_ids"].cpu().long().flatten(1)
        held = torch.zeros(len(ids), int(ids.max()) + 1, dtype=torch.bool).scatter_(1, ids, True)
        rows = [column.nonzero().flatten().tolist() for column in held.T]
        for experts in groups.values():
            visits.update((name, rows[expert] if expert < len(rows) else []) for expert, names in experts.items() for name in names)
    return visits


class _ReplicaGuards:
    """Admit one device charge on every replica at once. The host charge is already the one process's total."""

    def __init__(self, guards):
        self.guards = guards
        self.check = self._fan([guard.check for guard in guards], lambda readings: readings[0])

    def _fan(self, checks, result):
        from .memory_management import SEPARATE_RESERVATIONS

        def check(label, *, reserve_bytes=0, **device):
            return result([one(label, reserve_bytes=reserve_bytes, **device) for one in checks])
        setattr(check, SEPARATE_RESERVATIONS, getattr(checks[0], SEPARATE_RESERVATIONS, False))
        return check

    def reservation_probe(self):
        return self._fan([guard.reservation_probe() for guard in self.guards], all)


def stage1(spec, base, output, *, device="cuda", exl3_backend=None, folds=None, peers=()):
    """``folds(plan, fit, wires, token_scope) -> {shard: folder}`` is the Stage 1b hook
    (``pact_stage1b_run.stage1b``). ``peers`` names more devices of the same class: each sweeps whole sequence
    batches of the one draw. They change the time of Stage 1, never its bytes."""
    with ExitStack() as lifetime:
        return _stage1(spec, base, output, device, lifetime, exl3_backend=exl3_backend, folds=folds, peers=peers)


def _stage1(spec, base, output, device, lifetime, *, exl3_backend=None, folds=None, peers=()):
    import os
    import tempfile
    from time import monotonic
    import torch
    from .campaign_tier_store import hca_binder
    from .hardware_tiers import capability, planes, scratch_tiers
    from .pact_campaign_io import campaign_json
    from .pact_campaign_io import GATE_ESTIMATOR, stage1_sequence_batch
    from importlib.util import find_spec
    from .memory_management import release_streamed_anchor_allocator_cache, reserve_allocation
    from .pact_campaign_wire import _check_renders, campaign_rosters, render_groups, scored_wires
    from .pact_campaign_workspace import stage1_space, stage1_waves, reserve_stage1_wave
    from .pact_planning_contracts import completion_logit_mask, stage1_decode_always_a16, stage1_token_scope
    from .sequence_group_plan import batch_row_ranges, mask_targets, plan_sequence_groups

    device, *peers = replica_devices([device, *peers])
    stop = ReplicaStop()
    if exl3_backend is not None:
        scored_wires = partial(scored_wires, exl3_backend=exl3_backend)
    plan = read_pin(base, spec["plan_inputs"])
    measured_environment(plan, spec, "capture")
    default_batch = stage1_sequence_batch(plan, {})
    configured_batch = stage1_sequence_batch(plan, spec)
    topology = read_pin(base, spec["topology"])
    rosters = campaign_rosters(plan, topology, spec, "Stage 1", base)
    diags = read_tensors(base, spec["hout_diags"]) if "hout_diags" in spec else None
    wires = stage1_wires(rosters, base, plan, diags)
    from .pact_campaign_io import embedding_catalog, owns_lookup
    planned = plan.get("embedding", {})
    # A raw-only menu has no wire to pin; its first decoder shard still scores the lookup.
    raw_only = "formats" in planned and not planned["entries"] and any(owns_lookup(topology, sub) for sub, *_ in rosters)
    emb = planned if "embedding_wire" in spec or raw_only else None
    if emb:
        require("formats" in emb and sum(owns_lookup(topology, sub) for sub, *_ in rosters) == 1,
                "Stage 1 requires a variable embedding menu and its first decoder shard")
        emb_root, emb_catalog = embedding_catalog(plan, spec, base) if "embedding_wire" in spec else (None, {})
    fixed = plan["fixed_members"]
    block_menus = defaultdict(set)
    for _, block, _, formats in rosters:
        if block["module"] not in fixed:
            block_menus[block["module"]].update(formats)
    structures = {name: "routed_moe" if name in plan["stacks"] else "dense" for name in block_menus}
    member_structures = {m: structures[b["module"]] for _, b, members, _ in rosters if b["module"] not in fixed
                         for m in members}
    a16_only_members = stage1_a16_only_members(plan, rosters)
    rank_k = {m: plan["rank_shapes"][m][-1] for m in member_structures} if plan.get("tensor_parallel", 1) > 1 else None
    static, quantizers = stage1_quantizers(block_menus, structures)
    fit, fit_mask = stage1_fit_draw(spec, base, device, plan)
    seq_rows = {}
    token_scope = stage1_token_scope(spec, fit_mask is not None)
    hessian, entry_bytes, gram_keys = _stage1_hessians(
        plan, spec, base, token_scope, (m for _, _, members, _ in rosters for m in members))
    decode_always_a16 = stage1_decode_always_a16(spec, fit_mask is not None)
    logit_mask = completion_logit_mask(fit_mask, fit.shape) if token_scope == "completion" else None
    folders, sigma_fold = {}, spec.get("fold_sigma", "full")
    require(("encoder_capture" in spec) == (folds is not None),
            "an encoder_capture spec runs through pact_stage1b_run.stage1b")
    if folds is not None:  # Stage 1b: fold every stored trellis render on the encoder draw.
        require(plan.get("lane") == "pqx" and "early_stop_bounds" not in spec and not emb,
                "Stage 1b folds need a PQX trellis lane, every B2 window and no embedding menu")
        folders = folds(plan, fit, wires, token_scope)
        require(folders.keys() == set(range(len(wires))) and all(f.sigma == sigma_fold for f in folders.values()),
                "Stage 1b needs one folder per wire shard at the spec's sigma")
    input_globals = {}
    if any(static.values()):
        from .nvfp4_activation_contract import NVFP4_SERVED_ACTIVATION_CONTRACT as contract

        scales = read_tensors(base, spec["input_scales"])
        by_block = {}
        for sub_spec, block, members, _ in rosters:
            module = block["module"]
            if static.get(module):
                if module not in by_block:
                    by_block[module] = source_activation_scales(plan, block, scales, device, campaign=sub_spec)
                input_globals.update((name, by_block[module][name]) for name in members)
        del by_block, scales
        maxima = {n: contract.input_global_scale_from_max_abs(1.0) / scale for n, scale in input_globals.items()}
    else:
        maxima = {}
    start = monotonic()
    def progress(message):
        print(f"[stage1] {monotonic() - start:.3f}s {message}", flush=True)

    batch = min(configured_batch, len(fit))
    shards = [range(len(fit))]
    if peers:  # Each replica needs one whole batch.
        shards = batch_row_ranges(len(fit), batch, (1,) * min(1 + len(peers), -(-len(fit) // batch)))
        peers = peers[:len(shards) - 1]
    require(not peers or not spec.get("early_stop_bounds"), "a bounded Stage 1 run splits by unit, not by sequence")

    def load_replica(rows, at):
        """One streamed teacher over the global fit ``rows``. Only the first writes the source receipt."""
        guard = campaign_capture_guard(at)
        progress(f"device {capability(at)}, load teacher")
        model, profile, source_files, install, release, attest, window, inflight = streamed_teacher(
            plan, spec, base, output, lifetime, device=at, resource_check=guard.check,
            resource_probe=guard.reservation_probe, **({"reload": True} if rows.start else {}))
        progress("teacher head ready")
        where = f" on {at}" if peers else ""

        def settle(what):
            if torch.device(at).type == "cuda":
                # On unified memory the guard counts the allocator's spare blocks: log the step's peak, then return them.
                progress(f"{what}{where}: cuda peak allocated {torch.cuda.max_memory_allocated(at)} "
                         f"reserved {torch.cuda.max_memory_reserved(at)}")
                release_streamed_anchor_allocator_cache(at)
                torch.cuda.reset_peak_memory_stats(at)

        def install_layer(layer, ahead=None):
            stop.check()  # A sweep of a whole shard ends at its next layer when a peer fails.
            progress(f"install layer {layer}{where}")
            install(layer, ahead)

        def release_layer(layer):
            release(layer)
            settle(f"release layer {layer}")
        return SimpleNamespace(rows=rows, device=at, guard=guard, model=model, profile=profile, source_files=source_files,
                               install=install_layer, release=release_layer, settle=settle, attest=attest, window=window,
                               inflight=inflight, fit=fit[rows.start:rows.stop].to(at))

    replicas = [load_replica(rows, at) for rows, at in zip(shards, [device, *peers], strict=True)]
    home, devices = replicas[0], [r.fit.device for r in replicas]
    model, profile, source_files, install, release = home.model, home.profile, home.source_files, home.install, home.release
    require(all(r.source_files == source_files for r in replicas), "Stage 1 replicas read different sources")
    guard = home.guard if not peers else _ReplicaGuards([r.guard for r in replicas])

    def total(pairs):
        """The largest device charge, and the host charge of the whole process."""
        device, host = zip(*map(tuple, pairs), strict=True)
        return max(device), sum(host)

    def inflight():
        return total(r.inflight() for r in replicas)
    from .layer_streaming import _get_layer_list
    config = getattr(model.config, "text_config", model.config)
    for r in replicas:
        r.modules = {r.profile.live_to_recipe_name(k): v for k, v in r.model.named_modules()}
        # Each projection belongs to the decoder layer that owns its module; the rest are the head's.
        owner = {id(m): i for i, layer in enumerate(_get_layer_list(r.model)[1]) for m in layer.modules()}
        r.weights, r.layer_of, r.dense, r.stacks = [], [], {}, {}
        for sub, block, members, _ in rosters:
            weights, block_dense, packed = block_projections(plan, block, members, r.modules, r.profile, sparse="unit_formats" in sub)
            r.weights.append(weights)
            r.layer_of.append(min(owner.get(id(m), config.num_hidden_layers) for m in [*block_dense.values(), *(packed or ())[:1]]))
            name = block["module"]
            if name in fixed:
                continue
            r.dense.update(block_dense)
            if packed:
                module, groups = packed
                _, merged, _ = r.stacks.setdefault(name, (module, defaultdict(dict), r.layer_of[-1]))
                for parent, experts in groups.items():
                    merged[parent].update(experts)
    modules, weights_by_shard, layer_of, stacks = home.modules, home.weights, home.layer_of, home.stacks
    observation, *others = [_stage1_observation(plan, spec, r.model, r.modules, r.fit.device) for r in replicas]
    require(all(other == observation for other in others), "Stage 1 replicas differ in their numeric class")

    _require_tappable_experts(stacks)
    traces = _stage1_routes(plan, spec, base, output, fit, dict.fromkeys(layer for _, _, layer in stacks.values())) if stacks else {}
    unrouted = _trace_unrouted(stacks, traces)
    unscored = frozenset() if logit_mask is None else _causally_unscored(stacks, traces, logit_mask, config.num_hidden_layers)
    binding, visits, draw_tokens = None, None, {}
    if peers:
        from .pact_campaign_io import campaign_experts
        draw = plan_sequence_groups(
            len(fit), len(shards), seq_len=fit.shape[1], vocab_size=config.vocab_size, k_probes=spec["k_probes"],
            probe_seed=spec["seed_base"], batch_size=batch, targets=None if logit_mask is None else mask_targets(logit_mask),
            trace_digest=codec.sha256([spec["fit_ids"]["sha256"], spec.get("routing_traces"), spec["plan_inputs"]["sha256"]]),
            numeric_class=observation.get("numeric_class") or dict(  # A plan without a launcher image states no class.
                device_arch=fit.device.type, dtype_contract="unstated", grouped_backend=campaign_experts(plan)[0],
                image_digest="0" * 64))
        require([tuple(rows) for rows in shards] == [s.seq_indices for s in draw.shards], "Stage 1 shards differ from the draw")
        binding, visits, draw_tokens = draw.shards[0].draw_seed_binding, _stage1_visits(stacks, traces), dict(tokens=draw.token_count)
    logit_mask = None if logit_mask is None else logit_mask.to(fit.device)
    # Only a grouped forward binds every tapped row to the verified expert IDs.
    from .grouped_experts import active
    grouped = all(active(module) for r in replicas for module, _, _ in r.stacks.values())
    require(not peers or grouped, "an eager expert tap patches the process: use one Stage 1 replica")
    absent = unrouted if grouped else frozenset()
    for r in replicas:
        r.taps_at = defaultdict(lambda: ({}, []))
        for (_, block, members, _), layer in zip(rosters, layer_of, strict=True):
            if block["module"] not in fixed:
                r.taps_at[layer][0].update((m, r.dense[m]) for m in members if m in r.dense)
        for stack in r.stacks.values():
            r.taps_at[stack[2]][1].append(stack)
        r.swiglu = {at: _swiglu_taps(*taps, r.modules, member_structures) for at, taps in r.taps_at.items()}
        r.traces = {layer: {k: v[r.rows.start:r.rows.stop] for k, v in trace.items()} for layer, trace in traces.items()}
    taps_at = home.taps_at
    width = max((w.shape[1] for (_, b, _, _), weights in zip(rosters, weights_by_shard, strict=True)
                 if b["module"] not in fixed for w in weights.values()), default=0)
    # One sequence's boundary row of the BF16 teacher.
    streams = profile.hidden_streams(config)
    boundary = fit.shape[1] * config.hidden_size * streams * torch.bfloat16.itemsize
    def layer_bytes(layer):
        return _stage1_layer_bytes(config, layer, fit.shape[1], width, *taps_at.get(layer, ({}, [])), traces,
                                   spec["k_probes"], boundary, batch, streams, home.swiglu.get(layer))
    sigma = 0
    if any(not pqx_format(f) for *_, menu in rosters for f in menu) or (emb and emb_catalog):
        from tessera.alphabet import BF16_GRID
        sigma = 16 * len(set(BF16_GRID.values)) + 8
    spaces, fixed_work = {}, {}
    gpu_unpack = fit.device.type == "cuda" and find_spec("triton") is not None
    def space(i, aliases, names):
        fixed_block = rosters[i][1]["module"] in fixed
        weights = {n: weights_by_shard[i][n] for n in names}
        rows = B2Rows(len(fit), spec["k_probes"]) if folders else None
        # A shard keeps one gradient vector per visit. The first device holds its own beside the merged rows.
        held = B2Rows(max(map(len, shards)), spec["k_probes"], shard=True) if folders and peers else None
        charge = stage1_space(weights, wires[i][1].get(aliases[0], {}), cuda=fit.device.type != "cpu", sigma_bytes=sigma,
                              gpu_unpack=gpu_unpack, graph_bytes=0 if fixed_block else layer_bytes(layer_of[i]),
                              sequence_rows=rows, fold=any(map(is_fold, aliases)), entry_bytes=entry_bytes)
        # Each fold alias holds a second FP32 render; every alias keeps its own sequence rows.
        extra = sum(map(is_fold, aliases)) * sum(4 * w.numel() for w in weights.values()) + sum(
            (len(aliases) - 1) * rows.retained_bytes(n) + len(aliases) * (
                rows.transfer_bytes(n) + (held.retained_bytes(n) + 8 * n if held else 0)
                + 16 * rows.sequences * rows.probes * decode_always_a16)
            for n in (w.shape[0] for w in weights.values())) if rows else 0
        return charge._replace(renders=charge.renders + extra - sum(weights[n].nbytes for n in absent.intersection(weights)))

    def share(r, item):
        """The first device decodes. A peer holds the copied renders and scores them."""
        return item if r is home else item._replace(decode=0, host=item.score_host)

    def admits(item, checks):
        return all([share(r, item).check(check) for r, check in zip(replicas, checks, strict=True)])

    def partition(work, device_bytes, cpu_bytes):
        """Split only a refused routed group. Keep each expert's projections and all wire aliases together."""
        fits = [r.guard.reservation_probe() for r in replicas]
        def chunks(key, request):
            i, aliases, names = key
            if rosters[i][1]["module"] in plan["stacks"] and not admits(request.beside(device_bytes, cpu_bytes), fits):
                experts = defaultdict(list)
                for name in names:
                    experts[plan["expert_units"][name]["expert"]].append(name)
                if len(experts) > 1:
                    groups = list(experts.values())
                    mid = len(groups) // 2
                    for half in (groups[:mid], groups[mid:]):
                        members = tuple(n for expert in half for n in expert)
                        yield from chunks((i, aliases, members), space(i, aliases, members))
                    return
            yield key, request
        return dict(pair for key, item in work.items() for pair in chunks(key, item))

    for i, ((sub_spec, block, _, formats), weights) in enumerate(zip(rosters, weights_by_shard, strict=True)):
        root, catalog = wires[i]
        menus = sub_spec.get("unit_formats", dict.fromkeys(weights, formats))
        if folders:
            menus = {n: [*m, *(fold_alias(f, sigma_fold) for f in m if trellis_lane(f))] for n, m in menus.items()}
        groups = defaultdict(list)
        for name in weights:
            for group in render_groups(catalog, menus[name], name, root):
                groups[tuple(fmt for fmt, _ in group)].append(name)
        for aliases, names in groups.items():
            work = fixed_work if block["module"] in fixed else spaces
            work[i, aliases, tuple(names)] = space(i, aliases, names)
    first = min((layer_of[i] for i, _, _ in spaces), default=config.num_hidden_layers)
    if emb:
        require(spaces, "embedding scoring needs a variable decoder shard")
        first = -1
        emb_name = emb["owner"]
        lookup = model.get_input_embeddings()
        require(list(lookup.weight.shape) == emb["shape"], "teacher embedding differs from plan")
        emb_weights = {emb_name: lookup.weight}
        for r in replicas:
            r.lookup = r.model.get_input_embeddings()
        emb_spaces = {fmt: stage1_space(emb_weights, records, cuda=fit.device.type != "cpu", sigma_bytes=sigma,
                                     graph_bytes=layer_bytes(-1), gpu_unpack=gpu_unpack, lookup=True)
                      for fmt, records in emb_catalog.items()}
    recompute = {layer: layer_bytes(layer) for layer in range(first, config.num_hidden_layers + 1)}
    largest = _stage1_sweep_bytes(config, fit.shape[1], boundary, batch, recompute, streams)
    if fixed_work:
        fixed_work = partition(fixed_work, *total(r.window for r in replicas))
    window_device, window_host = total(_admit_stage1_window(
        r.guard, r.window, largest if spaces else 0, fixed_work.values()) for r in replicas)
    if peers:
        reserve_allocation(guard.check, "Stage 1 source windows", cpu_bytes=window_host, device_bytes=window_device)

    cells_by_shard = [defaultdict(dict) for _ in rosters]
    identities = [{} for _ in rosters]
    def decode(i, aliases, names, sources, role_views=None):
        # The views of an installed layer: a streamed layer has new storage at each install.
        _, block, _, _ = rosters[i]
        root, catalog = wires[i]
        selected = block_projections(plan, block, names, modules, profile, sparse=True)[0]
        if not absent.isdisjoint(selected):
            skipped = {n: selected.pop(n) for n in names if n in absent}
            kept = [a for a in aliases if not is_fold(a)]  # An absent expert has no render to fold.
            for member, candidates in _unrouted_cells(skipped, kept, root, catalog, identities[i]).items():
                cells_by_shard[i][member].update(candidates)
            if not selected:
                return {}
        sources.update(selected)
        rendered, cells = scored_wires(selected, aliases, root, catalog, plan["source_keys"], identities[i], role_views,
                                       check_health=False,
                                       **({"fold": folders[i]} if folders else {}))
        for member, candidates in cells.items():
            cells_by_shard[i][member].update(candidates)
        return rendered

    def check_wave(sources, renders, cells):
        _check_renders(sources, renders, hessian if gram_keys.keys() & sources.keys() else None,
                       gram_keys=gram_keys, pqx_cells=cells if plan.get("lane") == "pqx" else None)

    # A fixed-only job walks every layer, so the initialization audit covers the whole source.
    count = config.num_hidden_layers
    walk = sorted({layer_of[i] for i, _, _ in fixed_work} | (set() if spaces else set(range(count))))
    for position, layer in enumerate(walk):
        if layer < count:
            install(layer, next((after for after in walk[position + 1:] if after < count), None))
        try:
            for i, aliases, names in fixed_work:
                if layer_of[i] == layer:
                    # A fixed frame has one format. Release its renders before the next reservation.
                    sources = {}
                    check_wave(sources, decode(i, aliases, names, sources), cells_by_shard[i])
                    del sources
        finally:
            if layer < count:
                release(layer)
    if not spaces:
        progress(f"source initialization {home.attest()['status']}")
    if fixed_work and spaces:
        release_streamed_anchor_allocator_cache(fit.device)
    result, seen = {}, {}
    thresholds = {(n, f): v for n, menu in (spec.get("early_stop_bounds") or {}).items() for f, v in menu.items()}
    require(thresholds.keys() <= {(n, f) for _, aliases, names in spaces
                                  for n in names for f in aliases}, "unknown Stage 1 early-stop cell")
    with ExitStack() as scope:
        if spaces:
            # The reverse sweep always recomputes the head, priced or not.
            placement = partition(spaces, window_device, window_host)
            if emb:
                placement.update(emb_spaces)
            peaks = [max(*(s.renders + max(s.decode, s.score) for s in (share(r, item) for item in placement.values())), largest)
                     + window_device for r in replicas]
            host = max(s.host for s in placement.values()) + window_host
            reading = guard.check("Stage 1 scratch placement")
            progress(f"scratch placement beside device {peaks[0]} host {host} bytes: available "
                     f"{reading.get('host_mem_available_bytes')} reserved {reading.get('cuda_reserved_bytes')} "
                     f"host floor {reading.get('host_floor_bytes')}")
            # Placement never changes the bytes Stage 1 writes. The tiers are a host fact, not campaign input.
            declared = campaign_json(os.environ.get("PRISMAQUANT_SCRATCH_TIERS", "[]").encode())
            declared = scratch_shares(declared or [dict(path=tempfile.gettempdir())], len(replicas))
            for r, peak in zip(replicas, peaks, strict=True):
                def fits(cpu_bytes, device_bytes, guard=r.guard):
                    return reserve_allocation(guard.reservation_probe(), "Stage 1 scratch tier",
                                              cpu_bytes=host + len(replicas) * (cpu_bytes - host), device_bytes=device_bytes)
                tiers = scratch_tiers(capability(r.device), declared, fits=fits,
                                      beside=(peak, host), binder=lambda tier: hca_binder(tier.get("hca")))
                # Entered after its planes, so its exit joins all plane I/O before they close. A plane keeps a staging
                # buffer for each call that the sweep has in flight (a group of reads ahead, a direct read, a write): 3 or more.
                storage = scope.enter_context(ExitStack())  # Lazy planes must also outlive the sweep's I/O.
                mask = None if logit_mask is None else logit_mask[r.rows.start:r.rows.stop].to(r.device)
                r.sweep = scope.enter_context(LayerMajor(
                    r.model, r.fit, first, spec["k_probes"], spec["seed_base"],
                    planes(tiers, storage, r.fit.device, stages=max(3, batch + 2)), install=r.install, release=r.release,
                    batch=batch, position_mask=mask, **(dict(draw_tokens, first_row=r.rows.start) if peers else {})))
            count = home.sweep.count

            def score(windows, renders, menus, maxima, dense_of, cells, *, sequence_rows=None, completion_mask=None, **options):
                """Score one wave. With peers each shard returns its terms, and one join makes the serial sums."""
                options |= dict(completion_mask=completion_mask, sequence_rows=sequence_rows)
                if peers:
                    options |= dict(visits=visits, identity=codec.sha256([binding, cells]))
                else:
                    return measure_b2(fit, dense_of(home), renders, menus, maxima, spec["k_probes"], windows=windows[0],
                                      swiglu=home.swiglu.get(layer), route_trace=home.traces.get(layer), **options)

                def shard(r, windows):
                    copies = {id(t): t for t in renders.values()}  # Aliases share one render on every device.
                    copies = {at: t.to(r.device) for at, t in copies.items()}
                    rows = None if sequence_rows is None else B2Rows(len(fit), spec["k_probes"], shard=True)
                    if rows is not None:
                        rows.bind(r.fit.device)
                    mask = None if completion_mask is None else completion_mask[r.rows.start:r.rows.stop]
                    return measure_b2(r.fit, dense_of(r), {key: copies[id(t)] for key, t in renders.items()}, menus, maxima,
                                      spec["k_probes"], windows=windows, shard=r.rows, swiglu=r.swiglu.get(layer),
                                      route_trace=r.traces.get(layer),
                                      **options | dict(completion_mask=mask, sequence_rows=rows))
                parts = list(replica_windows(shard, windows, replicas, devices, stop=stop))
                return measure_b2(fit, dense_of(home), renders, menus, maxima, spec["k_probes"], parts=parts, **options)

            def drain(_, windows):
                for _ in windows:
                    pass

            progress(f"forward sweep: {count} layers, {len(fit)} sequences, first scored layer {first}")
            list(replica_windows(lambda r, _: r.sweep.forward(), replicas, replicas, devices, stop=stop))
            for layer, *_ in zip(*(r.sweep.reverse() for r in replicas), strict=True):
                dense_at = taps_at.get(layer, ({}, []))[0]
                for r in replicas:
                    r.taps = _stage1_taps(*r.taps_at.get(layer, ({}, [])), r.traces, r.sweep.groups(layer), r.fit.device)
                # The next layer's prefetch is not in the guard's reading until it lands: charge it to every wave.
                pending, host = inflight()
                reserve_allocation(guard.check, "Stage 1 layer recompute", cpu_bytes=host, device_bytes=recompute[layer] + pending)
                if layer == -1:
                    emb_cells, sources = {}, {}
                    def lookup_tap(r, _sequences, observe):
                        return projection_taps({emb_name: r.lookup}, [], observe)
                    for fmt in emb["formats"]:
                        if is_raw_embedding_format(fmt):  # The raw source bytes: zero B2 and no wire
                            emb_cells[fmt] = dict(shape=emb["shape"], wire_sha256=None, b2=0.0)
                            continue
                        admits(emb_spaces[fmt].beside(pending, host), [r.guard.check for r in replicas])
                        renders, cells = scored_wires(emb_weights, [fmt], emb_root, emb_catalog,
                                                      {emb_name: emb["tensor"]}, sources)
                        windows = [r.sweep.windows(-1, partial(lookup_tap, r), expected={emb_name}, propagate=False)
                                   for r in replicas]
                        scores, counts = score(windows, renders, [fmt], {}, lambda r: {emb_name: r.lookup.weight}, cells,
                                               structures={emb_name: "embedding"})
                        emb_cells[fmt] = cells[emb_name][fmt] | dict(b2=scores[emb_name, fmt])
                        seen.update(counts)
                        del renders
                    continue
                def plan_waves(remaining):
                    ahead = inflight()
                    chunks = partition(remaining, *ahead)
                    charged = {key: item.beside(*ahead) for key, item in chunks.items()}
                    waves = stage1_waves(charged, home.guard) if charged else [[]]
                    for r in replicas[1:] if charged else ():  # A peer can only cut a wave of the first device again.
                        waves = [part for wave in waves
                                 for part in stage1_waves({key: share(r, charged[key]) for key in wave}, r.guard)]
                    return chunks, charged, waves

                def reserve_wave(wave, check):
                    return all([reserve_stage1_wave(check(r.guard), wave, {key: share(r, layer_spaces[key]) for key in wave})
                                for r in replicas])

                chunks, layer_spaces, waves = plan_waves({k: s for k, s in spaces.items() if layer_of[k[0]] == layer})
                counts_at = None
                while waves:
                    if layer_spaces and not reserve_wave(waves[0], lambda guard: guard.reservation_probe()):
                        chunks, layer_spaces, waves = plan_waves({key: chunks[key] for wave in waves for key in wave})
                    wave = waves.pop(0)
                    # The input cotangents replace the output cotangents that each wave reads; no layer reads the first's.
                    windows = [r.sweep.windows(layer, r.taps, expected=dense_at.keys(), propagate=not waves and layer > first)
                               for r in replicas]
                    if not wave:
                        list(replica_windows(drain, windows, replicas, devices, stop=stop))
                        continue
                    reserve_wave(wave, lambda guard: guard.check)
                    renders, role_views, sources = {}, {}, {}
                    menus = {member: [] for i, (_, block, members, _) in enumerate(rosters)
                             if layer_of[i] == layer and block["module"] not in fixed for member in members}
                    progress(f"layer {layer}: decode {len(wave)} groups of physical wires")
                    for i, aliases, names in wave:
                        rendered = decode(i, aliases, names, sources, role_views)
                        renders.update(rendered)
                        for member in names:  # A fold alias is scored only where its fold exists.
                            menus[member].extend(a for a in aliases if not is_fold(a) or (member, a) in rendered)
                    del role_views, rendered  # No reference may outlive the wave's renders.
                    wave_cells = {n: cells_by_shard[i][n] for i, _, names in wave for n in names}
                    check_wave(sources, renders, wave_cells)
                    del sources
                    progress(f"layer {layer}: decoded {len(renders)} renders")
                    rows_at = B2Rows(len(fit), spec["k_probes"]) if folders else None
                    scores, counts = score(windows, renders, menus, maxima, lambda r: r.taps_at.get(layer, ({}, []))[0],
                                           [layer, wave_cells] if peers else None,
                                           unrouted=unrouted, sequence_rows=rows_at,
                                           structures=member_structures, rank_k=rank_k, profile=profile,
                                           batch=call_batch(layer, count, batch), unscored=unscored,
                                           decode_always_a16=decode_always_a16,
                                           completion_mask=fit_mask if decode_always_a16 else None,
                                           a16_only=a16_only_members,
                                           early_stop_bounds={k: v for k, v in thresholds.items()
                                                              if k[1] in menus.get(k[0], ())} if thresholds else None)
                    progress(f"layer {layer}: scored wave, {len(waves)} waves left")
                    require(counts.keys() == menus.keys(), "incomplete Stage 1 gradient counts")
                    require(counts_at is None or counts_at == counts, "gradient counts differ across Stage 1 waves")
                    counts_at = counts
                    result.update(scores)
                    if rows_at is not None:  # Both renders of each fold keep their rows for the price row.
                        kept = host_rows(rows_at.result(), ("b2_seq", "z", "b2_grad_out"))
                        require(all(ordered_sum(row["b2_seq"].tolist()) == scores[key] for key, row in kept.items()),
                                "per-sequence B2 rows differ from their prices")
                        seq_rows.update(kept)
                    del renders, windows
                    for r in replicas:
                        release_streamed_anchor_allocator_cache(r.fit.device)
                seen.update(counts_at or {})
                if layer == count:
                    for r in replicas:
                        r.settle("head reverse")  # the head stays resident, so no release() returns its spare blocks
            contracts = [r.attest() for r in replicas]
            require(all(contract == contracts[0] for contract in contracts), "Stage 1 replicas loaded different source state")
            progress(f"reverse sweep complete, source initialization {contracts[0]['status']}")
    bundled = "shards" in spec
    refs = []
    trace_ref = spec.get("routing_traces")
    for i, ((sub_spec, block, members, _), cells, (_, cache)) in enumerate(zip(rosters, cells_by_shard, wires, strict=True)):
        name, start, end = block["module"], sub_spec["start"], sub_spec["end"]
        directory = output / shard_suffix(sub_spec) if bundled else output
        cost_ref = {}
        if name not in fixed:
            for member, candidates in cells.items():
                for fmt, row in candidates.items():
                    score = result[member, fmt]
                    row.update(score if isinstance(score, dict) else {"b2": score})
                    if fmt in static[name]:
                        row.update(input_scales_sha256=spec["input_scales"]["sha256"],
                                   input_global_scale=input_globals[member])
            if folders:
                from safetensors.torch import save

                rows = {}
                for member, candidates in cells.items():
                    rows |= folders[i].select(member, candidates, result, seq_rows)
                if rows:
                    cost_ref["b2_rows"] = write(directory, "b2_rows.safetensors", save(rows))
            if emb and owns_lookup(topology, sub_spec):
                cells[emb_name] = emb_cells
                for fmt, records in emb_catalog.items():
                    cache.setdefault(fmt, {}).update(records)
                emb = None
            expert_units = plan.get("expert_units") or {}
            shard_mass = {}
            if layer_of[i] in traces:
                trace = traces[layer_of[i]]
                ids = trace["topk_ids"].reshape(-1).long()
                w = trace["topk_weights"].reshape(-1).double()
                routed_members = [m for m in cells if m in expert_units]
                if routed_members:
                    max_e = max(int(expert_units[m]["expert"]) for m in routed_members)
                    valid = ids >= 0
                    if valid.any():
                        max_e = max(max_e, int(ids[valid].max().item()))
                        per_expert = torch.bincount(ids[valid], weights=w[valid], minlength=max_e + 1)
                    else:
                        per_expert = torch.zeros(max_e + 1, dtype=torch.float64, device=ids.device)
                    for member in routed_members:
                        if member in unrouted or member in unscored:
                            shard_mass[member] = 0.0
                        else:
                            shard_mass[member] = float(per_expert[int(expert_units[member]["expert"])].item())
            unrouted_in_shard = sorted((unrouted | unscored) & cells.keys())
            cost = dict(served_quantizer=quantizers[name], plan_inputs_sha256=spec["plan_inputs"]["sha256"],
                per_unit=cells, sequences_with_gradient={member: seen.get(member, 0) for member in cells},
                **({"routing_mass": shard_mass} if shard_mass else {}),
                **({"unrouted_units": unrouted_in_shard} if unrouted_in_shard else {}),
                total_seqs=len(fit), seq_len=fit.shape[1], k_probes=spec["k_probes"], seed_base=spec["seed_base"],
                fit_ids_sha256=spec["fit_ids"]["sha256"], **trace_digests(spec),
                weights_sha256=next(iter(source_files.values())) if len(source_files) == 1 else codec.sha256(source_files),
                routing_traces_sha256=trace_ref["sha256"] if trace_ref else None, token_scope=token_scope, temperature=1.0,
                **({} if logit_mask is None else {"completion_tokens": int(logit_mask.sum())}),
                **({} if configured_batch == default_batch else {"sequence_batch": configured_batch}),
                **({"decode_always_a16": True} if decode_always_a16 else {}),
                probe_distribution="rademacher", components=["W", "A", "WA"], gate_estimator=GATE_ESTIMATOR,
                **weight_delta_fields(fmt for menu in cells.values() for fmt in menu), **cost_ref)
            cost_ref["sensitivity"] = write(directory, "sensitivity.json", codec.encoded(cost))
        manifest = dict(block=name, start=start, end=end, inputs=sub_spec, **observation,
            hessian_sha256=spec["hessian_reference"]["sha256"], **cost_ref,
            cache=write(directory, "cache.json", codec.encoded(dict(catalog=cache))))
        ref = write(directory, "shard.json", codec.encoded(manifest))
        write(directory, "shard.pin.json", codec.encoded(ref))
        refs.append(dict(ref, path=str(directory.relative_to(output) / ref["path"])))
    if bundled:
        ref = write(output, "bundle.json", codec.encoded(dict(shards=refs)))
        write(output, "bundle.pin.json", codec.encoded(ref))
