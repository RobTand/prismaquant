"""Perturb the routed experts of one early layer at one sealed pool rate.

Modes 1 to 3 trace the perturbation through the first index source after L05.
Mode 4 continues all three paths through the final layer. Compare KL at the
same depth, against the clean path with the same head. These are causal
diagnostics, not QuantMark submissions. One invocation is one DAG work item.
"""

from __future__ import annotations

import copy
import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from safetensors.torch import load_file

from . import dsv41_qm_suite as qm
from . import pqx_dsv41_dag as dag
from .io_engine import ordered_thread_map
from .mxfp4_widen import dequantize_mxfp4_source
from .pqx_dsv41_dag import need

MODES = ("fixed", "live_router", "live_both")
POOL_INPUT = "a305188b82c6c692a8a5c3e1f881306c1b88d6a94dae78e400b38de5614a914a"


@dataclass
class Choices:
    routes: tuple | None = None
    indices: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


@contextmanager
def decisions(block, shared, *, teacher=None, mode="live_both"):
    """Freeze discrete choices only. Recompute the unbiased scores at the live input."""
    need(mode in MODES and (teacher is not None or mode == "live_both"), "missing teacher choices")
    trace = Choices()

    def gate(module, inputs, output):
        weights, ids = output
        need(trace.routes is None and ids.ndim == 2 and ids.shape == weights.shape and ids.shape[1] == 6,
             "expected one top-six gate")
        if mode == "fixed":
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


def sparse_counts(a, b):
    """Intersection and size of valid teacher sets. Exclude unreachable -1 slots."""
    need(a.shape == b.shape and a.ndim == 2, "sparse index geometry")
    if a.shape[1] == 0:
        return a.new_zeros(2, dtype=torch.int64)
    b = b.sort(-1).values
    valid = a >= 0
    match = a == b.gather(1, torch.searchsorted(b, a.contiguous()).clamp_max(b.shape[1] - 1))
    return torch.stack(((valid & match).sum(), valid.sum()))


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
        overlap = sparse_counts(teacher.indices[mask], actual.indices[mask])
    diff = perturbed[mask].float() - clean[mask].float()
    energy = diff.square().sum((0, 2), dtype=torch.float64)
    return torch.cat((torch.stack((mask.sum(), flips, l1.double())), overlap, energy))


def summarize(totals):
    rows, initial = [], None
    for layer, values in sorted(totals.items()):
        n, flips, delta, hit, count, *energy = values.tolist()
        need(n > 0 and all(math.isfinite(v) for v in values.tolist()), "invalid ablation observations")
        norm = math.sqrt(math.fsum(energy))
        if initial is None:
            initial = norm
        rows.append(dict(layer=layer, scored_tokens=int(n), route_set_flip_rate=flips / n,
                         normalized_weight_l1=delta / n, sparse_slots=int(count),
                         sparse_index_overlap=hit / count if count else None,
                         mhc_stream_l2=[math.sqrt(e) for e in energy],
                         mhc_amplification=norm / initial if initial else None))
    return rows


def finite_kl(head, clean, perturbed, chunk=128):
    """Forward KL per token for the same FP32 head at an intermediate or final depth."""
    result = []
    for a, b in zip(clean.split(chunk), perturbed.split(chunk), strict=True):
        p, q = (torch.nn.functional.linear(x.float(), head).log_softmax(-1, dtype=torch.float64) for x in (a, b))
        result.append((p.exp() * (p - q)).sum(-1).clamp_min(0))
    return torch.cat(result)


def at_depth(block, paths, masks, rows, output):
    norm, head = output
    results = {name: [] for name in MODES}
    for mask, states in zip(masks, zip(*paths.values(), strict=True), strict=True):
        h = [norm(block.hc_pre(s.h, s.mix))[mask] for s in states]
        counts = mask.sum(1).tolist()
        for mode, student in zip(MODES, h[1:], strict=True):
            results[mode].extend([float(x.mean()) for x in finite_kl(head, h[0], student).split(counts)])
    return {mode: dict(layer=block.layer_id, row_kl=kl,
                       macro_kl=qm.macro([dict(r, row_kl=k) for r, k in zip(rows, kl, strict=True)]))
            for mode, kl in results.items()}


def run_modes(ref, pack, target, intervention):
    """All paths share the prefix and the input to the changed FFN."""
    horizon = min(i for i in ref.cfg.index_source_layers if i > 5)
    mask = torch.as_tensor(pack.mask > 0, device=ref.device)
    masks = torch.nn.functional.pad(mask, (0, 1)).split(ref.batch)
    clean = ref.start(pack.tokens)
    output = ref.output()
    totals = {name: {} for name in MODES}
    for block in ref.blocks(clean):
        layer = block.layer_id
        if layer < target:
            for state in clean:
                ref.step(block, state)
            continue
        if layer == target:
            paths = {"teacher": clean}
            for mode in MODES:
                paths[mode] = [qm.State(s.h, s.mix, copy.copy(s.shared), s.hashes) for s in clean]
            intervention.match_source(block)
        teachers = []
        for s in clean:
            with decisions(block, s.shared) as trace:
                ref.step(block, s)
            teachers.append(trace)
        if layer == target:
            intervention.install(block)
        for mode in MODES:
            for teacher, trace, s, valid in zip(clean, teachers, paths[mode], masks, strict=True):
                with decisions(block, s.shared, teacher=trace, mode=mode) as actual:
                    ref.step(block, s)
                sample = measure(teacher.h, s.h, trace, actual, valid)
                totals[mode][layer] = totals[mode].get(layer, 0) + sample
        if layer == horizon:
            local = at_depth(block, paths, masks, pack.rows, output)
    need(block.layer_id == ref.cfg.n_layers - 1, "incomplete remaining-layer replay")
    final = at_depth(block, paths, masks, pack.rows, output)
    return dict(modes_1_to_3=local, mode_4=final, layers={mode: summarize(t) for mode, t in totals.items()},
                router_delta_kl=final["live_router"]["macro_kl"] - final["fixed"]["macro_kl"],
                index_delta_kl=final["live_both"]["macro_kl"] - final["live_router"]["macro_kl"])


class PoolIntervention:
    def __init__(self, args):
        spec, _ = dag.load_dsv41_json(args.pool_input, POOL_INPUT)
        spec.update(pins=args.pins, generation_id="b53b34388fd04f83908ac093e543ecd6",
                    capture=dict(sha256="088493e86e48cc1e162e9d006f8029a59acae716d6cc3be30f8b7561c9cfdaed"))
        _, self.pool = dag.open_pool(spec)
        self.rate = args.rate
        self.layer = args.layer
        self.fmt = dag.format_urtq_name(self.rate)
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
            file = self.pool.root / name
            dag.dsv41_header(file, self.sha[name])
            return load_file(file)

        expected = {f"layers.{self.layer}.ffn.experts.{i}.w{j}": getattr(e, f"w{j}").weight
                    for i, e in enumerate(block.ffn.experts) for j in (1, 2, 3)}
        files = ordered_thread_map(read, self.files, max_workers=2, max_in_flight=2)
        for names, tensors in zip(self.files.values(), files, strict=True):
            for name in names:
                weight = expected.pop(name)
                value = qm.render(tensors, name + "|" + self.fmt, weight.device, rate=self.rate)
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
    args.arm, args.kv = "A", args.kv or "fp4"
    qm.configure(args)
    pack = qm.Pack.load(args.pack, args.scope, qm.quantmark()[0])
    intervention = PoolIntervention(args)
    ref = qm.Reference(args)
    with ref.model.set_dtype(torch.bfloat16), qm.kv_mode(ref.model, args.kv):
        result = run_modes(ref, pack, args.layer, intervention)
    result.update(schema="dsv41.route_ablation.v1", layer=args.layer, routed_bpw=args.rate,
                  pool_sha256=intervention.pool.sha256, reference=ref.identity, target_gemm="bf16",
                  scope=args.scope, corpus_sha256=qm.PUBLIC, rows=pack.rows)
    dag.write_dsv41_json(args.out, result)
    print(args.out, result["mode_4"]["live_both"]["macro_kl"], flush=True)


if __name__ == "__main__":
    main()
