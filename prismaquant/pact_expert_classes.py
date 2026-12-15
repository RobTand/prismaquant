"""Partition routed experts in original router coordinates at a fixed resource price."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice, product
from functools import lru_cache
from math import fsum, isfinite

import numpy as np
from tessera.metadata import FP8_T2
from tessera.resident_pricing import pricing_backend

from .activation_operators import e2m1_multiclass_supported, routed_scale_class
from .commingling_receipt import ScaleRung, expert_role_indices, rate_of
from .pact_campaign_roles import PROJECTIONS, format_lane
from .pact_continuous_surface import Choice, continuous_domain
from .pact_v2_mixed_domain import _projection_layout, profile_metadata, routed_scale_price
from .tessera_formats import get_tessera_family


@dataclass(frozen=True)
class RoutedStorage:
    """Rank-local price from Tessera's exporter, including shared tables and indices.

    table_keys are the served table SHA-256 values in ORIGINAL expert order.
    For a selected profile, bind each key to its physical projection wire.
    """

    family: str
    activation_contract: str
    platform: str
    library: str | None
    hidden: int
    intermediate: int
    table_keys: tuple[tuple[str, str, str], ...]
    tp_size: int = 1
    tp_rank: int = 0
    scale_groups: tuple[tuple[int, int], ...] = ()

    @property
    def uses_tables(self):
        return self.activation_contract != FP8_T2

    def legal_rates(self, projection):
        return _routed_rates(self.family,self.activation_contract,self.platform,self.library,self.hidden,self.intermediate,
                             self.tp_size,self.tp_rank,projection)

    def parts(self, profiles):
        from tessera.export_serving import routed_stack_resident_bytes
        from tessera.serving_plan import family_for

        if len(profiles) != len(self.table_keys) or not profiles:
            raise ValueError("table keys must cover every expert")
        if self.scale_groups:
            groups = dict(self.scale_groups)
            profiles = [tuple(ScaleRung(q, groups[q]) if q in groups else q for q in pair) for pair in profiles]
        metadata = profile_metadata(profiles, self.family)
        layouts, delta = [], 0
        for slot, expert in enumerate(metadata["expert_ids"]):
            a, b = profiles[expert]
            for proj, q, digest in zip(PROJECTIONS, (a, a, b), self.table_keys[expert], strict=True):
                down = proj == "down_proj"
                rows, cols = (self.hidden, self.intermediate) if down else (self.intermediate, self.hidden)
                layout = dict(_projection_layout(self.family, "routed_moe", rows, cols, rate_of(q)),
                              group="w2" if down else "w13", projection=proj, expert=slot, table_sha256=digest)
                if isinstance(q, ScaleRung):
                    from tessera.export_serving import routed_unit_rank_cut
                    cut = routed_unit_rank_cut(layout, self.tp_size, self.tp_rank)
                    fields, change = routed_scale_price(self.family, self.activation_contract, q, cut["rows"], cut["cols"])
                    layout.update(fields)
                    delta += change
                layouts.append(layout)
        family = family_for(get_tessera_family(self.family).payload_grid())
        if self.activation_contract == FP8_T2:
            from tessera.fragment_geometry import require_routed_stack
            require_routed_stack(self.hidden, self.intermediate, metadata["expert_classes"], self.tp_size)
        parts = routed_stack_resident_bytes(family, len(profiles), layouts, expert_classes=metadata["expert_classes"],
                                            native_library=self.library, activation_contract=self.activation_contract,
                                            backend=pricing_backend(self.platform), tp_size=self.tp_size, tp_rank=self.tp_rank)
        return sum(parts) + delta, metadata

    def marginal_bytes(self, q13, q2):
        """Vary one group at a time. The one-expert differences remove all fixed storage."""
        from dataclasses import replace

        one = replace(self, table_keys=self.table_keys[:1])
        base, _ = one.parts([(q13[0], q2[0])])
        return ([one.parts([(q, q2[0])])[0]-base for q in q13],
                [one.parts([(q13[0], q)])[0]-base for q in q2])


@lru_cache(maxsize=256)
def _routed_rates(family, activation, platform, library, hidden, intermediate, tp, rank, projection):
    """Use the producer's rank cut and the loader's physical projection checks."""
    from tessera.activation_operators import require_full_activation_k
    from tessera.errors import GrammarError
    from tessera.fragment_geometry import require_routed_stack
    from tessera.grammar import Q256_UNIT
    from tessera.metadata import ROUTES, TESSERA_BF16, TESSERA_NVFP4, routed_native_library
    from tessera.serving_plan import family_for
    from tessera.export_serving import routed_unit_rank_cut
    from tessera.routed_fused import fused_routed_unit_shape_refusal

    if projection not in PROJECTIONS or type(tp) is not int or tp < 1 or not 0 <= rank < tp:
        raise ValueError("invalid routed projection or rank")
    native = family_for(get_tessera_family(family).payload_grid())
    routed_native_library(native, {"native_library":library, "activation_contract":activation}, projection)
    window_family = "value" if native == TESSERA_BF16 else "e4m3"
    down = projection == "down_proj"
    rows, cols = (hidden, intermediate) if down else (intermediate, hidden)
    if intermediate % tp:
        return ()
    require_full_activation_k("routed_moe", activation, tp > 1)
    rates = []
    for q in continuous_domain(family,"routed_moe",activation,projection).rates:
        try:
            layout = dict(_projection_layout(family,"routed_moe",rows,cols,q), projection=projection,
                          group="w2" if down else "w13", expert=0)
            cut = routed_unit_rank_cut(layout,tp,rank)
            # Mixed column schedules have an exact quota per producer superblock.
            if down and tp > 1 and len(set(layout["rates"])) > 1 and cut["cols"] % Q256_UNIT:
                continue
            if activation == FP8_T2:
                require_routed_stack(hidden,intermediate,[{"q256":{"w13":[q,q],"w2":[q]}}],tp)
            elif platform.startswith("sm_") and family == "TESSERA_E2M1_K2":
                col_mult = ROUTES[TESSERA_NVFP4]["columns_multiple"]
                row_mult = 256 if down else 128
                if cut["cols"] < 256 or cut["cols"] % col_mult or cut["rows"] <= 0 or cut["rows"] % row_mult:
                    continue
            elif platform.startswith("sm_"):
                if fused_routed_unit_shape_refusal(window_family,projection.removesuffix("_proj"),rows=cut["rows"],
                        cols=cut["cols"],rates=cut["rates"],window_bits=cut["window_bits"]):
                    continue
        except GrammarError:
            continue
        rates.append(q)
    return tuple(rates)


def _interval_minima(prefix, missing):
    """For each nonempty interval, minimize its summed price over a shared rung."""
    experts = len(prefix)-1
    cost = np.full((experts+1, experts+1), np.inf)
    rate = np.zeros(cost.shape, dtype=int)
    for end in range(1, experts+1):
        sums = prefix[end] - prefix[:end]
        if missing is not None:
            sums[missing[end] != missing[:end]] = np.inf
        best = sums.argmin(axis=1)
        cost[:end, end] = sums[np.arange(end), best]
        rate[:end, end] = best
    return cost, rate


@dataclass(frozen=True)
class ExpertPartition:
    choice: Choice
    metadata: dict
    provenance: dict
    unrestricted_lower_bound: float


def prepare_expert_partition(curves, storage: RoutedStorage, *, max_classes, with_relaxation=False):
    """Prepare one stack's loss and resident tables for repeated KKT prices."""
    if type(max_classes) is not int or not 1 <= max_classes <= 4:
        raise ValueError("max_classes must be in [1, 4]")
    if max_classes > 1 and (storage.platform != "sm_121" or (
            storage.family == "TESSERA_E2M1_K2" and not e2m1_multiclass_supported())):
        raise ValueError("multi-class planning requires a supported sm_121 routed kernel")
    names = tuple(curves)
    triples = [[curves[names[i]] for i in triple] for triple in expert_role_indices(names)]
    if len(triples) != len(storage.table_keys) or any(
            (c.unit, c.family, c.structure, c.activation_contract) !=
            (name, storage.family, "routed_moe", storage.activation_contract) for name, c in curves.items()):
        raise ValueError("expert curves differ from the routed storage scope")
    if any(c.scale_groups != storage.scale_groups for c in curves.values()):
        raise ValueError("expert scale groups differ from routed storage")
    scales = dict(storage.scale_groups)
    by_plane = {}
    for c in curves.values():
        for q in c.rates:
            by_plane.setdefault(routed_scale_class(storage.family, scales.get(q)), set()).add(q)
    menus = [menu for menu in by_plane.values() if all(
        menu.intersection(g.rates, u.rates) and menu.intersection(d.rates) for g,u,d in triples)]
    if not menus:
        raise ValueError("expert projections have no common routed scale plane")
    parts = [_prepare_partition(triples, storage, max_classes, menu) for menu in menus]
    def select(price):
        return min((solve(price) for solve, _ in parts), key=lambda p: (p[2] + price*p[1], p[1]))
    if with_relaxation:
        return select, lambda price: min(bound(price) for _, bound in parts)
    return select


def _prepare_partition(triples, storage, max_classes, menu):
    def rate_table(groups, legal_rates):
        allowed = [menu.intersection(legal_rates, *(c.rates for c in group)) for group in groups]
        if any(not menu for menu in allowed):
            raise ValueError("expert projection has no executable rate in its measured envelope")
        rates = sorted(set.union(*allowed))
        loss = np.array([[fsum(c.prediction(q) for c in group) if q in menu else np.inf for q in rates]
                         for group, menu in zip(groups, allowed, strict=True)])
        spread = np.max(np.where(np.isfinite(loss), loss, -np.inf), axis=1) - loss.min(axis=1)
        return rates, loss, spread
    q13, w13, spread13 = rate_table([t[:2] for t in triples], storage.legal_rates("gate_proj"))
    q2, w2, spread2 = rate_table([t[2:] for t in triples], storage.legal_rates("down_proj"))
    dispersion = spread13 + spread2
    b13, b2 = storage.marginal_bytes(q13, q2)
    experts = len(triples)
    qs = list(islice(product(q13, q2), min(max_classes, experts)))
    overhead = {}
    for k in range(1, len(qs)+1):
        profiles = qs[:k] + [qs[0]]*(experts-k)
        size, _ = storage.parts(profiles)
        overhead[k] = size - sum(b13[q13.index(a)]+b2[q2.index(b)] for a,b in profiles)
    deltas13, deltas2 = np.array(b13), np.array(b2)
    def partition(byte_price):
        if not isfinite(byte_price) or byte_price < 0:
            raise ValueError("invalid byte price")
        cost13 = w13 + byte_price*deltas13
        cost2 = w2 + byte_price*deltas2
        # Sort by each expert's ungrouped optimum at the current price.
        # Marginal loss dispersion and original expert ID break ties.
        demand = deltas13[cost13.argmin(axis=1)] + deltas2[cost2.argmin(axis=1)]
        order = np.lexsort((np.arange(experts), dispersion, demand))
        def prefixes(values):
            values = values[order]
            denied = ~np.isfinite(values)
            zero = np.zeros((1, values.shape[1]))
            missing = np.vstack((zero, denied.cumsum(axis=0))) if denied.any() else None
            return np.vstack((zero, np.where(denied, 0., values).cumsum(axis=0))), missing
        left, absent13 = prefixes(cost13)
        right, absent2 = prefixes(cost2)
        spans = min(max_classes, experts)
        fees = {k: byte_price*(n-overhead[1]) for k,n in overhead.items()}
        if not any(fees.values()) and absent13 is None and absent2 is None and len(q13)*len(q2) < experts:
            cuts = _profile_cuts(left, right, spans)
        else:
            cuts = _class_cuts((left, absent13), (right, absent2), spans, fees)
        best = None
        for spans in cuts:
            profiles = np.empty((experts,2),dtype=int)
            for start,end,a,b in spans:
                profiles[order[start:end]] = a,b
            a,b = profiles.T
            count = len(set((g,d) for _,_,g,d in spans))
            size = int(overhead[count] + deltas13[a].sum()+deltas2[b].sum())
            loss = float(w13[np.arange(experts),a].sum()+w2[np.arange(experts),b].sum())
            key = loss+byte_price*size, count, size
            if best is None or key < best[0]:
                best = key, profiles, size, loss
        if best is None:
            raise ValueError("no feasible class partition covers all expert rate envelopes")
        _, indices, size, loss = best
        return np.column_stack((np.take(q13, indices[:,0]), np.take(q2, indices[:,1]))), size, loss

    def unrestricted(byte_price):
        # Drop class occupancy and let each expert select both projections independently.
        return (float((w13 + byte_price*deltas13).min(axis=1).sum()
                      + (w2 + byte_price*deltas2).min(axis=1).sum())
                + byte_price * min(overhead.values()))
    return partition, unrestricted


def _class_cuts(left, right, limit, fees):
    """Price distinct openings. With at most four spans, only five patterns can reopen a class."""
    c13, r13 = _interval_minima(*left)
    c2, r2 = _interval_minima(*right)
    costs = c13 + c2
    n = len(costs)-1
    suffix = [np.full(n+1, np.inf)]
    suffix[0][n] = 0.
    parents = []
    best = np.inf
    for k in range(1, limit+1):
        paths = costs + suffix[-1]
        ends = paths.argmin(axis=1)
        parents.append(ends)
        suffix.append(paths[np.arange(n+1), ends])
        if k in fees and suffix[k][0] + fees[k] < best:
            best = suffix[k][0] + fees[k]
            spans, start = [], 0
            for previous in reversed(parents):
                end = previous[start]
                spans.append((start, end, r13[start,end], r2[start,end]))
                start = end
            yield spans

    def partitions(start, remaining, spent):
        if remaining == 1:
            if costs[start,n] + spent < best:
                yield ((start,n),)
            return
        for end in np.flatnonzero(costs[start] + suffix[remaining-1] + spent < best):
            for rest in partitions(end, remaining-1, spent+costs[start,end]):
                yield ((start,end), *rest)

    for pattern in ("ABA", "ABAB", "ABAC", "ABCA", "ABCB"):
        count, k = len(set(pattern)), len(pattern)
        if k > limit or count not in fees or suffix[k][0] + fees[count] >= best:
            continue
        for spans in partitions(0, k, fees[count]):
            total, rates = fees[count], {}
            for label in dict.fromkeys(pattern):
                group = [span for span, key in zip(spans, pattern) if key == label]
                pair = []
                for prefix, missing in (left, right):
                    values = sum(prefix[b]-prefix[a] for a,b in group)
                    if missing is not None:
                        for a,b in group:
                            values[missing[b] != missing[a]] = np.inf
                    rate = values.argmin()
                    total += values[rate]
                    pair.append(rate)
                rates[label] = pair
            if total < best:
                best = total
                yield [(a,b,*rates[label]) for (a,b), label in zip(spans, pattern)]


def _profile_cuts(left, right, max_classes):
    """Factor min_{start,p} DP[start]+prefix[end,p]-prefix[start,p] by rate pair."""
    prefix = (left[:,:,None]+right[:,None,:]).reshape(len(left),-1)
    dp = np.full(len(left),np.inf)
    dp[0] = 0.
    parents = []
    for _ in range(max_classes):
        costs = dp[:-1,None]-prefix[:-1]
        minima = np.minimum.accumulate(costs,axis=0)
        starts = np.maximum.accumulate(np.where(costs == minima,np.arange(len(costs))[:,None],0),axis=0)
        value = minima+prefix[1:]
        profile = value.argmin(axis=1)
        columns = np.arange(len(costs))
        dp = np.r_[np.inf,value[columns,profile]]
        parents.append((starts[columns,profile],profile))
        spans,end = [],len(costs)
        for previous,indices in reversed(parents):
            start = previous[end-1]
            a,b = divmod(indices[end-1],right.shape[1])
            spans.append((start,end,a,b))
            end = start
        yield spans


def partition_experts(curves, storage: RoutedStorage, *, max_classes, byte_price):
    """Return the best proposal at this price and reconcile its complete native footprint."""
    order = tuple(curves)
    partition, relaxed = prepare_expert_partition(curves, storage, max_classes=max_classes, with_relaxation=True)
    profiles, size, loss = partition(byte_price)
    pairs = profiles.tolist()
    actual, metadata = storage.parts(pairs)
    if size != actual:
        raise ValueError("class storage differs from the native producer")
    provenance = {order[i]:curves[order[i]].selection(q)
                  for triple,(gate,down) in zip(expert_role_indices(order),pairs,strict=True)
                  for i,q in zip(triple,(gate,gate,down),strict=True)}
    return ExpertPartition(Choice({u:p["format"] for u,p in provenance.items()},loss,actual),metadata,provenance,relaxed(byte_price))
