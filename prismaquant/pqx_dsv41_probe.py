"""Loss of each routed rung on a few 16-output blocks of each projection, with the production codecs (#6661). No render is stored.

The codes of an output block do not depend on the other blocks of its matrix, so a probe encodes ``S`` blocks and skips the rest. The search
factors are those of production, so the codes of a block are bit-equal to those of the complete encode at the same gain. The differences:

* The Grams add FP32 products in FP64. FP64 products take 16 times longer on a Spark.
* One constant gain for each rate (``GAIN``) replaces the search on sample tiles.
* A URTQ1 column takes its best scale in closed form. The encoder refits both scale vectors. MXL1 has no free scale.
* The loss is that of the model and not that of the encoder: its Gram has no damping, and its unit is one routed token.

``probe.json`` is the only output. ``pqx_dsv41_probe_select`` makes prices from it. Only the workers need Torch, so each function imports it."""
from contextlib import closing
from dataclasses import replace
import math
import threading
import time

from .pqx_dsv41_contract import PRICE_ROLES, factor_dsv41_gram
from .pqx_dsv41_pool import check, is_digest, need

SCHEMA = "dsv41.probe.v1"
ROLES = (*PRICE_ROLES, "w2")
CODECS = {"urtq1": ("URTQ1",), "mxl1": ("MXL1",), "all": ("URTQ1", "MXL1")}
#: 474 stored cells of 31 experts take one of two adjacent gains at each rate. This one costs 0.08% of the loss on average.
GAIN = {0.5: 0.82, 0.75: 0.82, 1: 0.91, 1.25: 0.97, 1.5: 0.97, 1.75: 1.03, 2: 1.03, 2.5: 1.03, 3: 1.10}
SEARCH_MAX = 65504.0  # The kernels refuse a larger target or gain with the status 0x1.
FIRST_EXPONENT, EXPONENTS = 114, 26  # The raw exponents that merged planes can use. An MXL1 plane can hold 114 to 140.


# ---- the document --------------------------------------------------------------------------------------------------------


def codec_rates(plan, codec):
    """The routed rates of one codec slice, in menu order."""
    families = plan.get("codec_family", {})
    return [r for r in plan["menus"]["routed"] if families.get(str(int(256 * r)), "URTQ1") in CODECS[codec]]


def plane_bytes(span, exceptions, shape):
    n, k = shape
    return 16 + 4 * span + 72 * math.ceil(n * k / 16384) + 16 * exceptions


def _check_plane(info, shape, where):
    """The inventory of one MXL1 plane: the whole matrix, and both halves on each axis that TP2 can split."""
    need(isinstance(info, dict) and info.keys() == {"plane_bytes", "span", "exceptions", "sha256", "row", "column"} and is_digest(info["sha256"]),
         f"{where}: MXL1 plane fields")
    parts = [info, *info["row"], *info["column"]]
    need(len(info["row"]) == len(info["column"]) == 2 and all(type(p[k]) is int for p in parts for k in ("span", "exceptions"))
         and all(1 <= p["span"] <= 27 and 0 <= p["exceptions"] <= math.prod(shape) // 512 for p in parts)
         and all(p["span"] <= info["span"] for p in parts) and info["plane_bytes"] == plane_bytes(info["span"], info["exceptions"], shape),
         f"{where}: MXL1 plane inventory")


def validate_probe_doc(doc, *, layer, codec, rates, blocks, experts, capture_manifest_sha256, code_sha256, shapes=None, files=()):
    """Refuse a probe of other inputs, a missing expert or rate, a loss that is not finite and nonnegative, and each stored tensor.

    ``shapes`` = ``{role: [N, K]}``. Without it, the document must still have a shape for each role."""
    where = f"probe L{layer:02d}-{codec}"
    need(not [f for f in files if str(f).endswith(".safetensors")], f"{where}: a probe stores no tensor")
    need(isinstance(doc, dict) and doc.get("schema") == SCHEMA and codec in CODECS, f"{where}: not a probe document")
    want = dict(layer=layer, codec=codec, rates=list(rates), blocks_per_proj=blocks, capture_manifest_sha256=capture_manifest_sha256, code_sha256=code_sha256)
    bad = sorted(k for k, v in want.items() if doc.get(k) != v or type(doc.get(k)) is not type(v))
    need(rates and not bad, f"{where}: another {', '.join(bad) or 'menu'}")
    real = lambda x: type(x) is float and math.isfinite(x) and x >= 0
    need(real(doc.get("x2")) and doc["x2"] > 0, f"{where}: no input energy")
    held = check.mapping(doc.get("shapes"), where=f"{where} shapes")
    need(held.keys() == set(ROLES) and all(isinstance(v, list) and len(v) == 2 and all(type(n) is int and n > 0 for n in v) for v in held.values())
         and shapes in (None, held), f"{where}: another matrix shape")
    rows = check.mapping(doc.get("experts"), where=f"{where} experts")
    need(rows.keys() == set(map(str, range(experts))), f"{where}: the experts are not 0 to {experts - 1}")
    lattice = codec != "urtq1"
    for e, row in rows.items():
        need(isinstance(row, dict) and row.keys() == {"samples", "losses"} | ({"mxl1_planes"} if lattice else set())
             and type(row["samples"]) is int and row["samples"] >= 0, f"{where}: expert {e} fields")
        need(isinstance(row["losses"], list) and len(row["losses"]) == 3
             and all(isinstance(loss, list) and len(loss) == len(rates) and all(map(real, loss)) for loss in row["losses"]),
             f"{where}: expert {e} needs one finite, nonnegative loss for each projection and rate")
        if lattice:
            need(len(row["mxl1_planes"]) == 3, f"{where}: expert {e} planes")
            for role, info in zip(ROLES, row["mxl1_planes"]):
                _check_plane(info, held[role], f"{where}: expert {e}.{role}")
    return doc


# ---- blocks and planes ---------------------------------------------------------------------------------------------------


def pick_blocks(energy, count):
    """``count`` blocks in proportion to their predicted loss ``energy [E, N/16]``: one from each of ``count`` strata of equal mass."""
    import torch

    mass, order = torch.sort(energy, dim=1, descending=True)
    total = mass.sum(1, keepdim=True)
    share = mass.cumsum(1) / torch.where(total > 0, total, 1.0)  # A matrix of zeros has no mass. Each of its blocks is good.
    at = (torch.arange(count, dtype=share.dtype, device=share.device) + 0.5) / count
    return order.gather(1, torch.searchsorted(share, at.expand(len(share), -1).contiguous()).clamp_max(energy.shape[1] - 1))


def merge_planes(planes):
    """``(shifts, plane)``: one MXL1 header for several matrices. Matrix ``j`` moves by ``2^shifts[j]`` into exponents of its own.

    ``mxfp4_search`` reads only the stretch table of a plane, and a power of two changes no FP32 cost, so the codes stay bit-equal."""
    import torch

    if len(planes) == 1:
        return [0], planes[0]
    at, shifts, table = FIRST_EXPONENT, [], []
    for plane in planes:
        lo, span = int(plane[2]) & 255, int(plane[2]) >> 8
        shifts.append(at - lo)
        table.append(plane[8:8 + 2 * span].clone().view(torch.float32) * 2.0 ** (at - lo))
        at += span
    used = at - FIRST_EXPONENT
    need(used <= EXPONENTS, "the exponents of these matrices do not fit in one plane")
    head = torch.tensor([0x584D, 0x314C, FIRST_EXPONENT | used << 8, 0, 0, 0, 0, 0], dtype=torch.int16)
    return shifts, torch.cat((head, torch.cat(table).view(torch.int16)))


def split_planes(planes, group):
    """Neighbours that share one launch: at most ``group`` matrices, with at most ``EXPONENTS`` exponents together."""
    parts, start, used = [], 0, 0
    for j, plane in enumerate(planes):
        span = int(plane[2]) >> 8
        if j - start == group or j > start and used + span > EXPONENTS:
            parts.append(slice(start, j))
            start, used = j, 0
        used += span
    return [*parts, slice(start, len(planes))]


class Batch:
    """``E`` projections ``[N, K]`` of one shape: all that no rate and no choice of blocks changes. Projections can share a factor.

    ``Q`` is the encoder module. ``h`` of a factor is the metric of the losses. The search uses only its other fields."""

    def __init__(self, Q, ctx, weights, factors, p_outs, sources=None):
        import torch

        dev, (self.n, self.k) = ctx.device, weights[0].shape
        self.Q, self.ctx, self.sources = Q, ctx, sources
        self.w, self.h = [w.to(dev, torch.float32) for w in weights], [f.h.to(dev) for f in factors]
        unique = {id(f): f for f in factors}
        self.of = torch.tensor([list(unique).index(id(f)) for f in factors], device=dev)
        with Q.ieee_matmul_ctx():
            self.lower = torch.stack([f.lower.to(dev) for f in unique.values()])
            self.order = torch.stack([f.order.to(dev) for f in factors])
            self.rows = torch.stack([Q._block_rows(o) for o in self.order])[:, :, None]
            self.beta = torch.tensor([f.beta for f in factors], device=dev)[:, None, None]
            self.omega = torch.stack([f.omega.to(dev) for f in factors])
            start = [self._start(w, o, p) for w, o, p in zip(self.w, self.omega, p_outs, strict=True)]
        self.p, self.u, self.v, live_in, self.live_out, self.energy = map(torch.stack, zip(*start))
        unit = lambda x: (x.view(len(x), -1, 16) / x.view(len(x), -1, 16).amax(2, keepdim=True).clamp_min(1e-30)).view(x.shape)
        self.live, self.a = live_in.gather(1, self.rows), unit(self.omega.sqrt() * torch.where(live_in, self.u, 0.0)).gather(1, self.rows)
        self.b = unit(self.p.sqrt() * torch.where(self.live_out, self.v, 0.0))

    def _start(self, w, omega, p_out):
        """``(p, u, v, live inputs, live outputs, predicted loss of each block)`` of one projection, as ``encode_urtq_batch`` starts."""
        Q = self.Q
        x = w.T.contiguous()[None]
        live_in, live_out = (x != 0).any(2, keepdim=True), (x != 0).any(1, keepdim=True)
        p = Q.output_price(p_out, self.n, w.device)[0]
        u, v = Q._axis_scales(lambda a, b: x[:, :, a:b], [(0, self.n)], live_in, live_out, self.k, self.n)
        return p, u[0], v[0], live_in[0], live_out[0], ((x[0].square() * omega).sum(0) * p[0]).double().view(-1, 16).sum(1)


class Probe:
    """``S`` blocks of each projection of a batch: ``blocks`` is their number, for ``pick_blocks``, or ``[E, S]``."""

    def __init__(self, batch, blocks):
        import torch

        b, Q = batch, batch.Q
        self.b = b
        self.blocks = pick_blocks(b.energy, blocks) if isinstance(blocks, int) else blocks
        self.energy, self.total = b.energy.gather(1, self.blocks), b.energy.sum(1)
        cols = (self.blocks[:, :, None] * 16 + torch.arange(16, device=b.p.device)).flatten(1)
        take = lambda x: x.gather(2, cols[:, None])
        self.p, self.v, self.live_out, unit = take(b.p), take(b.v), take(b.live_out), take(b.b)
        self.w = torch.stack([w[c].T for w, c in zip(b.w, cols)])
        self.x, self.gain = self.w.gather(1, b.rows.expand_as(self.w)), self._tiles(b.a * unit).clamp_min(Q.GAIN_FLOOR).half()
        self.codes, self.lattice = None, {}

    def _tiles(self, x):
        """``[E, K, 16 S]`` to ``[K/16, E, S, 256]``: the tiles of one step are contiguous."""
        return self.b.Q.pack_tiles(x).transpose(0, 1).contiguous()

    def sweep(self, search):
        """The reverse block loop of ``encode_urtq_batch``. ``search(targets, step)`` returns the quantized values of one input block."""
        import torch

        b, err = self.b, torch.zeros_like(self.x)
        for i in range(b.k // 16 - 1, -1, -1):
            s, done = slice(16 * i, 16 * i + 16), slice(16 * i + 16, b.k)
            err[:, s] = self.x[:, s] - search(self.x[:, s] + b.beta * torch.bmm(b.lower[:, done, s][b.of].mT, err[:, done]), i)
        return torch.empty_like(err).scatter_(1, b.rows.expand_as(err), self.x - err)  # The render, in source order.

    def _keep(self, steps):
        """``codes``: the words of each step ``{i: [E, ...]}`` of the encode order as ``[E, K/16, ...]`` of the source order."""
        import torch

        x, at = torch.stack([steps[i] for i in range(len(steps))]).transpose(0, 1), self.b.order
        self.codes = torch.empty_like(x).scatter_(1, at.view(*at.shape, *[1] * (x.ndim - 2)).expand_as(x), x)

    def losses(self, render, fit):
        """FP64 ``[E, S]``: the priced loss of each block. ``fit`` gives each output column its best scale, as the stored ``sv`` can.

        It comes from the error and not from the energies of the source and the render. One w2 of layer 21 has an energy of 2.8e9 and a loss of 0.5
        at 3.75 bpw, and FP32 products keep only 24 bits.

        A w2 with one visit has a Gram of rank 1, so the best scale of each column makes its loss zero. The rounded sum can then be below zero. A Gram has
        ``|H_ik| <= sqrt(H_ii H_kk)``, so each FP32 product of a column is at most ``(sum |e_i| sqrt(H_ii))^2`` in total. The rounding of its ``K`` terms
        is ``sqrt(K) 2^-24`` of that sum (Higham and Mary, 2019). A column below this limit does not come from a Gram, and the probe stops."""
        import torch

        gram, dot = lambda x: torch.stack([h @ y for h, y in zip(self.b.h, x)]), lambda x, y: (x * y).sum(1, keepdim=True, dtype=torch.float64)
        if fit:
            product = gram(render)
            cross, power = dot(self.w, product), dot(render, product)
            render = render * torch.where((power > 0) & (cross > 0), cross / power, 1.0).float()
        error = self.w - render
        loss, size = dot(error, gram(error)), dot(error.abs(), torch.stack([h.diagonal() for h in self.b.h]).sqrt()[:, :, None])
        need(bool((loss >= -(error.shape[1] ** 0.5) * 2.0 ** -24 * size.square()).all()), "a Gram of the probe is not positive semidefinite")
        return (loss * self.p).view(len(render), -1, 16).sum(2).clamp_min(0)

    def estimate(self, blocks):
        """The loss of each whole projection: the mean ratio to the predicted loss, times the predicted total. A block of zeros has no loss."""
        import torch

        return torch.where(self.energy > 0, blocks / self.energy, 0.0).mean(1) * self.total

    def scale(self, gain):
        """``[E, K, 1]`` in encode order: the start scales under one gain, or one gain for each projection."""
        import torch

        b = self.b
        grid = torch.as_tensor(gain, dtype=torch.float32, device=b.u.device).view(-1, 1, 1) / b.ctx.book_rms
        return (b.u * grid).gather(1, b.rows)

    def urtq1(self, rate, gain=None, keep=False):
        """The render of the blocks at one URTQ1 rate. ``keep`` stores the raw windows in ``codes``."""
        import torch

        Q, ctx, live = self.b.Q, self.b.ctx, self.b.live
        status, args, scale, kept = ctx.new_status(), ctx.rate_args(rate, True), self.scale(GAIN[rate] if gain is None else gain), {}

        def search(t, i):
            s = slice(16 * i, 16 * i + 16)
            target = Q.pack_tiles(torch.where(live[:, s], t / scale[:, s] / self.v, 0.0))
            y, code = ctx.search(target, self.gain[i], status=status, **args)
            if keep:
                kept[i] = code[:, 0]
            return torch.where(live[:, s] & self.live_out, Q.unpack_tiles(y) * scale[:, s] * self.v, 0.0)
        with Q.ieee_matmul_ctx():
            render = self.sweep(search)
        ctx.check(status)
        self._keep(kept) if keep else None
        return render

    def _shifted(self, group):
        """The merged planes of ``group`` matrices each, and the gains and exponents of all steps in their shifted range."""
        import torch

        b, out = self.b, self.lattice.get(group)
        if out is None:
            parts = split_planes([s.plane for s in b.sources], group)
            merged = [merge_planes([s.plane for s in b.sources[part]]) for part in parts]
            shift = [x for m in merged for x in m[0]]
            power = torch.exp2(torch.tensor(shift, dtype=torch.float32, device=b.p.device))[:, None, None]
            gain = self._tiles((b.omega.gather(1, b.rows) * self.p).sqrt()) / power
            # One exact power of two for each matrix changes no choice. Without the floor, a matrix of zero gains gives NaN.
            gain = (gain * torch.exp2(-torch.ceil(torch.log2(gain.amax((0, 2, 3)).clamp_min(1e-30))))[:, None, None]).contiguous()
            need(bool((gain.isfinite() & (gain >= 0) & (gain <= SEARCH_MAX)).all()), "an MXL1 gain is outside the range of the search kernel")
            exps = [(s.exponents.view(b.k // 16, -1, 16)[:, at][order] + x).to(torch.uint8) for s, at, order, x in zip(b.sources, self.blocks, b.order, shift)]
            out = self.lattice[group] = parts, [m[1].to(b.p.device) for m in merged], power, gain, torch.stack(exps, 1).contiguous()
        return out

    def mxl1(self, rate, group=6, keep=False):
        """The render at one MXL1 rate. ``group`` matrices share each launch: six with S = 8 are 48 tiles, one for each SM of a GB10."""
        import torch

        Q, ctx, q, size = self.b.Q, self.b.ctx, int(4 * rate), self.blocks.shape[1]
        parts, planes, power, gain, exps = self._shifted(group)
        status, work, kept = ctx.new_status(), ctx._reserve(ctx.backend.mxfp4_workspace_bytes(group * size, q)), {}

        def search(t, i):
            x = Q.pack_tiles(t)[:, 0] * power
            out, words = torch.empty_like(x), []
            for part, plane in zip(parts, planes):
                packed, got = ctx.backend.mxfp4_search(x[part].view(-1, 256), gain[i, part].view(-1, 256), exps[i, part].view(-1, 16), plane, q, work, status=status)
                out[part] = got.view(-1, size, 256)
                words.append(packed.view(-1, size, 4 * q)) if keep else None
            if keep:
                kept[i] = torch.cat(words)
            return Q.unpack_tiles((out / power)[:, None])
        with Q.ieee_matmul_ctx():
            render = self.sweep(search)
        ctx.check(status)
        self._keep(kept) if keep else None
        return render


# ---- one layer -----------------------------------------------------------------------------------------------------------


class Fp32Products:
    """The pinned sweep, but a Gram adds FP32 products in FP64."""

    def __init__(self, sweep):
        self.sweep = sweep

    def __getattr__(self, name):
        return getattr(self.sweep, name)

    @staticmethod
    def gram64(h, x, blocks=4):
        x, k = x.float(), h.shape[0] // blocks
        for i in range(blocks):
            h[i * k:(i + 1) * k, i * k:] += x[:, i * k:(i + 1) * k].T @ x[:, i * k:]
        return h


def undamped_factor(Q, gram, role):
    """The search factor of production, with each of its checks. Its ``h`` is the Gram before the damping."""
    hess, n, prior = gram
    return replace(factor_dsv41_gram(Q, hess, n, prior, role), h=hess if prior is None else Q.shrink_cold_expert_gram(hess, prior, n))


def input_energy(bank):
    """The mean squared norm of an FFN input row of the layer."""
    import torch

    rows, total = len(bank.w), torch.zeros((), dtype=torch.float64, device=bank.dev)
    for lo in range(0, rows, bank.sweep.TILE):
        x = bank.x[torch.arange(lo, min(rows, lo + bank.sweep.TILE), device=bank.x.device)].to(bank.dev)
        total += x.float().square().sum(dtype=torch.float64)
    return float(total / rows)


def probe_layer(inputs, ctx, layer, experts, slices, *, batch, group=6, check_memory=lambda label: None):
    """``(mean input energy, shapes, {expert: record}, seconds without work)`` of one layer. ``slices`` = ``[(lattice, rates, blocks)]``, in the order of
    the rates of the document.

    One thread reads the next ``batch`` experts and builds their Grams while the GPU searches."""
    import torch
    from .io_engine import ordered_thread_map

    common, bank, out, turn, waited = inputs.common, inputs.experts, {}, threading.Lock(), 0.0
    Q, bank.sweep = common.Q, Fp32Products(bank.sweep)
    x2, name = input_energy(bank), f"layers.{layer}.ffn.experts.{{}}.{{}}".format

    def load(ids):
        with turn:
            step = {k: v for k, v in common.leaves(inputs.t, layer, ids).items() if ".experts." in k}
            return inputs.batch(step)

    steps = [experts[i:i + batch] for i in range(0, len(experts), batch)]
    with torch.no_grad(), closing(ordered_thread_map(load, steps, max_workers=2, max_in_flight=2)) as batches:
        for ids in steps:
            start = time.perf_counter()
            b, losses, samples = next(batches), {}, {}
            waited += time.perf_counter() - start
            for roles in (PRICE_ROLES, ("w2",)):  # w1 and w3 share the Gram of w1.
                factors, units = {}, []
                for e in ids:
                    gram = b["gram"].pop(name(e, roles[0]))
                    f = factors[e] = undamped_factor(Q, gram, roles[0])
                    samples[e] = gram[1]
                    # The blend has any scale, and its trace must be the energy x2 of one token. The Gram of w2 is a sum over the tokens.
                    units.append(1 / torch.tensor(max(gram[1], 1), dtype=torch.float64, device=f.h.device) if roles == ("w2",) else x2 / f.h.diagonal().sum(dtype=torch.float64))
                    del gram
                leaves = [name(e, r) for e in ids for r in roles]
                part = Batch(Q, ctx, [b["w"][k] for k in leaves], [factors[e] for e in ids for _ in roles], [b["price"][k][0] for k in leaves],
                             [b["mxl1"][k] for k in leaves] if any(lattice for lattice, *_ in slices) else None)
                units = torch.stack(units).repeat_interleave(len(roles))
                del factors, f
                rows = []
                for lattice, rates, blocks in slices:
                    probe = Probe(part, blocks)
                    for rate in rates:
                        render = probe.mxl1(rate, group) if lattice else probe.urtq1(rate)
                        rows.append(probe.estimate(probe.losses(render, fit=not lattice)) * units)
                losses |= dict(zip(leaves, torch.stack(rows, 1).tolist(), strict=True))
                del part, probe
            shapes = {r: list(b["w"][name(ids[0], r)].shape) for r in ROLES}
            for e in ids:
                out[str(e)] = dict(samples=samples[e], losses=[losses[name(e, r)] for r in ROLES])
                if b["mxl1"]:
                    sources = [b["mxl1"][name(e, r)] for r in ROLES]
                    out[str(e)]["mxl1_planes"] = [dict(s.info, plane_bytes=s.plane.numel() * s.plane.element_size()) for s in sources]
            del b
            check_memory(f"experts {ids[0]} to {ids[-1]}")
    return x2, shapes, out, waited
