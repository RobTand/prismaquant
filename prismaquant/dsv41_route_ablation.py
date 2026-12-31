"""Perturb the routed experts of one early layer at one sealed pool rate.

Modes 1 to 3 trace the perturbation through the first index source after L05.
Mode 4 continues all paths through the final layer. The routes-only control
replays the changed top-six IDs on clean experts. Compare KL at the
same depth, against the clean path with the same head. These are causal
diagnostics, not QuantMark submissions. One invocation is one DAG work item.
"""

from __future__ import annotations

import math
import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from safetensors.torch import load

from . import dsv41_qm_suite as qm
from . import pqx_dsv41_dag as dag
from .io_engine import ordered_thread_map
from .mxfp4_widen import dequantize_mxfp4_source
from .pqx_dsv41_dag import need
from .pqx_dsv41_workers import _drop_page_cache
from .tensor_digests import tensor_payload_buffer

MODES = ("fixed", "live_router", "live_both", "routes_only")
POOL_INPUT = dag.QM_POOL


@dataclass
class Choices:
    routes: tuple | None = None
    indices: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


@contextmanager
def decisions(block, shared, *, teacher=None, mode="live_both", flipped=None):
    """Use live mass except in the clean control, which keeps the teacher mass at each top-k rank."""
    need(mode in MODES and (teacher is not None or mode == "live_both"), "missing teacher choices")
    trace = Choices()

    def gate(module, inputs, output):
        weights, ids = output
        need(trace.routes is None and ids.ndim == 2 and ids.shape == weights.shape and ids.shape[1] == 6,
             "expected one top-six gate")
        if mode == "routes_only":
            need(flipped is not None and flipped.shape == ids.shape, "missing perturbed routes")
            weights, ids = teacher.routes[0], flipped
        elif mode == "fixed":
            ids = teacher.routes[1]
            logits = torch.nn.functional.linear(inputs[0].float(), module.weight.float()) / module.gate_temp
            scores = torch.nn.functional.softplus(logits).sqrt().gather(1, ids)
            weights = scores / (scores.sum(1, keepdim=True) + 1e-20) * module.route_scale
        trace.routes = weights, ids
        return trace.routes

    def index(module, inputs, output):
        need(trace.indices is None, "repeated index source")
        if mode != "live_both":
            need(teacher.indices is not None and teacher.indices.shape == output.shape, "teacher sparse indices")
            output = teacher.indices
            shared.candidates = teacher.candidates
        trace.indices, trace.candidates = output, shared.candidates
        return output

    with ExitStack() as hooks:
        hooks.enter_context(block.ffn.gate.register_forward_hook(gate))
        if block.attn.indexer is not None:
            hooks.enter_context(block.attn.indexer.register_forward_hook(index))
        yield trace
        need(trace.routes is not None and (block.attn.indexer is None or trace.indices is not None),
             "missing route or sparse observation")


def measure(clean, perturbed, teacher, actual, mask):
    """Accumulate counts before division. Align routing mass by expert ID."""
    def routes(trace):
        w, ids = (v[mask.flatten()] for v in trace.routes)
        return w.float() / w.float().sum(-1, keepdim=True), ids

    p, a = routes(teacher)
    q, b = routes(actual)
    flips = (a.sort(-1).values != b.sort(-1).values).any(-1).sum()
    same = a.unsqueeze(2) == b.unsqueeze(1)
    aligned = (q[:, None, :] * same).sum(-1)
    l1 = (aligned - p).abs().sum() + (q * ~same.any(1)).sum()
    overlap = flips.new_zeros(2)
    if teacher.indices is not None:
        overlap = qm.sparse_counts(teacher.indices[mask], actual.indices[mask])
    diff = perturbed[mask].float() - clean[mask].float()
    energy = diff.square().sum((0, 2), dtype=torch.float64)
    return torch.cat((torch.stack((mask.sum(), flips, l1.double())), overlap, energy))


def summarize(totals):
    rows, initial, onset = [], None, None
    for layer, values in sorted(totals.items()):
        n, flips, delta, hit, count, *energy = values.tolist()
        need(n > 0 and all(math.isfinite(v) for v in values.tolist()), "invalid ablation observations")
        norm = math.sqrt(math.fsum(energy))
        if initial is None and norm:
            initial, onset = norm, layer
        rows.append(dict(layer=layer, scored_tokens=int(n), route_set_flip_rate=flips / n,
                         normalized_weight_l1=delta / n, sparse_slots=int(count),
                         sparse_index_overlap=hit / count if count else None,
                         mhc_stream_l2=[math.sqrt(e) for e in energy], mhc_reference_layer=onset,
                         mhc_amplification=norm / initial if initial else None))
    return rows


def at_depth(block, paths, masks, rows, output):
    norm, head = output
    results = {name: [] for name in MODES}
    for mask, states in zip(masks, zip(*paths.values(), strict=True), strict=True):
        h = [norm(block.hc_pre(s.h, s.mix))[mask] for s in states]
        counts = mask.sum(1).tolist()
        for mode, student in zip(MODES, h[1:], strict=True):
            results[mode].extend([float(x.mean()) for x in qm.finite_kl(head, h[0], student).split(counts)])
    return {mode: dict(layer=block.layer_id, row_kl=kl,
                       macro_kl=qm.macro([dict(r, row_kl=k) for r, k in zip(rows, kl, strict=True)]))
            for mode, kl in results.items()}


def run_modes(ref, pack, target, intervention, compare):
    """All paths share the prefix and the input to the changed FFN."""
    horizon = min(i for i in ref.cfg.index_source_layers if i > 5)
    masks = qm.scored_masks(pack.mask, ref.device, ref.batch)
    clean = ref.start(pack.tokens)
    output = ref.output()
    totals = {name: {} for name in MODES}
    final = None
    for block in ref.blocks(clean):
        layer = block.layer_id
        if layer < target:
            for state in clean:
                ref.step(block, state)
            del block
            continue
        if layer == target:
            paths = {"teacher": clean, **{mode: [s.fork() for s in clean] for mode in MODES[:-1]}}
            intervention.match_source(block)
        teachers = []
        for s in clean:
            with decisions(block, s.shared) as trace:
                ref.step(block, s)
            teachers.append(trace)
        if layer == target:
            # Only expert weights change here, after the gate. Flips can start in the next layer.
            paths["routes_only"] = [s.fork() for s in clean]
            intervention.install(block)
        flipped = {}
        for mode in MODES:
            for i, (teacher, trace, s, valid) in enumerate(zip(clean, teachers, paths[mode], masks, strict=True)):
                if mode == "routes_only" and layer == target:
                    actual = trace
                else:
                    with decisions(block, s.shared, teacher=trace, mode=mode, flipped=flipped.get(i)) as actual:
                        ref.step(block, s)
                if mode == "live_router":
                    flipped[i] = actual.routes[1]
                sample = measure(teacher.h, s.h, trace, actual, valid)
                totals[mode][layer] = totals[mode].get(layer, 0) + sample
        if layer == horizon:
            local = at_depth(block, paths, masks, pack.rows, output)
        if layer == ref.cfg.n_layers - 1:
            final = at_depth(block, paths, masks, pack.rows, output)
        del block
    need(final is not None and layer == ref.cfg.n_layers - 1, "incomplete remaining-layer replay")

    def scores(mode):
        return [dict(row, row_kl=k) for row, k in zip(pack.rows, final[mode]["row_kl"], strict=True)]

    router = qm.paired(scores("fixed"), scores("live_router"), compare)
    return dict(modes_1_to_3=local, mode_4=final, layers={mode: summarize(t) for mode, t in totals.items()},
                router_delta_kl=router["delta_kl"], router_delta_ci95=router["ci95"], router_paired=router,
                routes_only="clean experts, live_router top-six IDs, teacher mass by rank and teacher sparse indices",
                index_delta_kl=final["live_both"]["macro_kl"] - final["live_router"]["macro_kl"])


def read_pool_tensors(path, expected):
    """Check the marker against the same bytes used to render the intervention."""
    with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as f:
        tensors = load(f.read())
    _drop_page_cache(path)
    digest = dag.IncrementalSha256()
    for name, t in sorted(tensors.items()):
        digest.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        digest.update(tensor_payload_buffer(t.reshape(-1)))
    need(digest.hexdigest() == expected, f"{path}: pool tensor digest differs")
    return tensors


class PoolIntervention:
    def __init__(self, args):
        spec, _ = dag.load_dsv41_json(args.pool_input, POOL_INPUT)
        spec.update(pins=args.pins, generation_id="b53b34388fd04f83908ac093e543ecd6",
                    capture=dict(sha256="088493e86e48cc1e162e9d006f8029a59acae716d6cc3be30f8b7561c9cfdaed"))
        _, self.pool = dag.open_pool(spec)
        self.rate = args.rate
        self.layer = args.layer
        self.fmt = dag.routed_format({}, self.rate)
        rows, at, self.sha = self.pool.layer(args.layer)
        self.files = {}
        for name, menu in rows.items():
            if ".ffn.experts." in name:
                need(menu[self.fmt]["admitted"], f"unadmitted {name} at {self.rate} bpw")
                self.files.setdefault(at[name, self.fmt], []).append(name)

    @staticmethod
    def match_source(block):
        # Use BF16 GEMMs on both sides of the intervention. Keep the source policy elsewhere.
        for expert in block.ffn.experts:
            for linear in (expert.w1, expert.w2, expert.w3):
                w = dequantize_mxfp4_source(linear.weight.view(torch.int8), linear.scale, dtype=torch.bfloat16)
                linear.weight = torch.nn.Parameter(w, requires_grad=False)
                linear.scale = None

    def install(self, block):
        def read(name):
            return read_pool_tensors(self.pool.root / name, self.sha[name])

        expected = {f"layers.{self.layer}.ffn.experts.{i}.w{j}": getattr(e, f"w{j}").weight
                    for i, e in enumerate(block.ffn.experts) for j in (1, 2, 3)}
        files = ordered_thread_map(read, self.files, max_workers=2, max_in_flight=2)
        for names, tensors in zip(self.files.values(), files, strict=True):
            for name in names:
                weight = expected.pop(name)
                value = qm.render_pqx_weight(tensors, name + "|" + self.fmt, weight.device, rate=self.rate)
                need(weight.shape == value.shape, f"pool shape for {name}")
                weight.copy_(value)
        need(not expected, "incomplete routed intervention")


@torch.inference_mode()
def main(argv=None):
    p = qm.parser()
    p.description = __doc__
    p.add_argument("--layer", type=int, choices=range(6), required=True)
    p.add_argument("--rate", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--pool-input", type=qm.Path, default=qm.Path("/pool.json"))
    args = p.parse_args(argv)
    args.arm, args.kv, args.product_precision = "A", args.kv or "fp4", "fp8_fp4"
    qm.configure(args)
    verifier, compare = qm.quantmark()
    pack = qm.Pack.load(args.pack, args.scope, verifier)
    intervention = PoolIntervention(args)
    ref = qm.Reference(args)
    with qm.tiled_prefill(ref.model), qm.kv_mode(ref.model, args.kv):
        result = run_modes(ref, pack, args.layer, intervention, compare)
    result.update(schema="dsv41.route_ablation.v1", layer=args.layer, routed_bpw=args.rate,
                  pool_sha256=intervention.pool.sha256, reference=ref.identity, target_gemm="bf16",
                  scope=args.scope, corpus_sha256=qm.PUBLIC, rows=pack.rows)
    qm.write_qm_measurement(args, result)
    print(args.out, result["mode_4"]["live_both"]["macro_kl"], flush=True)


if __name__ == "__main__":
    main()
