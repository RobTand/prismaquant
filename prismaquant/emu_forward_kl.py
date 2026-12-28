"""Measure offline forward KL against the loaded BF16 model.

Render each selected Linear with the registry or its resident production
weight. Apply the inverse smooth scale before optional activation rounding.

Two model copies won't co-reside for 4B on a 128 GB unified-memory box, so this
runs **two passes over one resident model**: pass 1 buffers bf16 teacher
log-probs (fp32, CPU) chunk-by-chunk; pass 2 swaps the weights in place and
computes KL against the buffer. Original weights are restored after.

KL / confident-position / top-1 convention is the repo's served metric
(``KL(P_bf16 || Q_quant) = Σ_v p·(log p −
log q)`` per position); it matches the historical served-scoring script's
convention. A position is **BF16-confident** when the teacher top-1
probability strictly exceeds ``_CONFIDENT_PROB`` (0.5 — the majority
threshold, derived next to the constant); top-1 agreement is
``argmax P == argmax Q``. Here it is computed full-vocab in fp32 (bf16 KL
differencing is a known measurement floor in this repo), not from served top-K.
Every emitted result stamps the cut that produced it as
``confident_prob_cut``, so a ``kl_confident`` number always carries the
convention it was computed under and cannot silently disagree with another
tool's number.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Mapping

import torch

from . import format_registry as fr
from .format_registry import weighted_quantize_dequantize
from prismaquant.source_format_contracts import PASSTHROUGH_SOURCE_REQUIREMENTS
from .measure_quant_cost import canonical_linear_name
from .digests import DIRECT_ASCII_SPACED_LAX, bytes_sha256hex
from .kl_fisher import forward_kl_per_token

# Teacher-confident threshold: teacher top-1 prob must strictly exceed this
# for a position to enter the clean confident lane.
#
# The value 0.5 is the majority threshold, not an intuition number, and the
# derivation is the cut itself: a top-1 probability strictly above 0.5 means
# the top-1 token holds more mass than all other tokens combined, so the
# argmax is invariant to ANY redistribution of the remaining mass. No smaller
# cut has that property (at top-1 <= 0.5 the runner-up mass can tie or beat
# the leader under some redistribution), and no larger cut is needed for it.
# That invariance is exactly what "the model has actually decided" means for
# a lane whose job is to separate decided positions from undecided ones, so
# 0.5 is the unique cut with the required property. Do not retune it without
# re-deriving the lane; the value stamped into each result
# (``confident_prob_cut``) names the convention that produced the number.
_CONFIDENT_PROB = 0.5


def _git_commit() -> str | None:
    from prismaquant.aura_provenance import (producer_git_head_commit as _git_head_commit)

    return _git_head_commit()


_sha256 = bytes_sha256hex


# ---------------------------------------------------------------------------
# Weight / activation emulation
# ---------------------------------------------------------------------------

def _tensor_stamp(tensor):
    if tensor is None:
        return None
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return str(tensor.dtype), list(tensor.shape), _sha256(memoryview(data.numpy()))


def _checkpoint_sha256(model):
    return DIRECT_ASCII_SPACED_LAX.sha256({
        "config": model.config.to_json_string(use_diff=False),
        "state": {k: _tensor_stamp(t) for k, t in model.state_dict().items()},
    })


def _wants_act_emulation(spec: fr.FormatSpec) -> bool:
    return spec.family != "gguf" and spec.act_quant_changes_input


class _WeightSwapper:
    """Context manager: swap target Linear weights + hook activations, restore."""

    def __init__(self, model, targets, *, act_emulation: bool, production_cache=None):
        self._targets = []
        self._orig = []
        self._handles = []
        self.fallback_counts = {}
        self.operations = {}
        render = {}
        for name, mod, spec, cw, smooth in targets:
            quantize = act_emulation and _wants_act_emulation(spec)
            if quantize and spec.static_activation_contract is not None:
                raise ValueError(f"{name}: {spec.name} requires a calibrated served activation scale")
            weight = None
            if spec.requires_production_render:
                if production_cache is None or smooth is not None or cw is not None:
                    raise ValueError(f"{name}: {spec.name} requires a resident production render")
                weight = production_cache.get_resident(name, spec.name)
                if weight.shape != mod.weight.shape:
                    raise ValueError(f"{name}: production render shape differs")
            render[name] = (spec.name, _tensor_stamp(smooth), _tensor_stamp(cw), _tensor_stamp(weight))
            self.operations[name] = set()
            self._targets.append((name, mod, spec, cw, smooth, weight, quantize))
        self.render_sha256 = DIRECT_ASCII_SPACED_LAX.sha256(render)

    def __enter__(self):
        try:
            for name, mod, spec, cw, smooth, weight, quantize in self._targets:
                w = mod.weight.data
                if smooth is not None:
                    smooth = smooth.to(w)
                if weight is None:
                    weight = weighted_quantize_dequantize(spec, w if smooth is None else w * smooth, cw)
                self._orig.append((mod, w))
                mod.weight.data = weight.to(w)
                if smooth is not None or quantize:
                    self._handles.append(mod.register_forward_pre_hook(
                        self._input_hook(name, spec, smooth, quantize), with_kwargs=True))
                else:
                    self.operations[name].add("weight_only")
        except BaseException:
            self.__exit__()
            raise
        return self

    def _input_hook(self, name, spec, smooth, quantize):
        def hook(module, args, kwargs):
            x = args[0] if args else kwargs["input"]
            operation = "weight_only"
            if smooth is not None:
                x = x / smooth.to(x)
                operation = "rescale"
            if quantize:
                try:
                    x = spec.activation_quantize_dequantize(x).to(x)
                except Exception:
                    key = (name, spec.name)
                    self.fallback_counts[key] = self.fallback_counts.get(key, 0) + 1
                else:
                    operation = spec.activation_contract or spec.name
                    if smooth is not None:
                        operation = "rescale+" + operation
            self.operations[name].add(operation)
            if args:
                return (x, *args[1:]), kwargs
            return args, dict(kwargs, input=x)
        return hook

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        for mod, w in self._orig:
            mod.weight.data = w
        self._handles.clear()
        self._orig.clear()
        return False


def _collect_targets(model, format_map: Mapping[str, dict]):
    """Resolve format_map (qname -> {'format', 'col_weights'}) to live modules.

    Passthrough entries (BF16 / FP8_SOURCE / identity qdq with no activation
    emulation) are skipped — swapping them is a no-op and keeping them out
    guarantees an all-passthrough map yields KL == 0 exactly.
    """
    import torch.nn as nn

    targets = []
    matched = set()
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        qname = canonical_linear_name(name)
        entry = format_map.get(qname)
        if entry is None:
            continue
        matched.add(qname)
        fmt = entry["format"] if isinstance(entry, Mapping) else entry
        spec = fr.get_format(fmt)
        cw = entry.get("col_weights") if isinstance(entry, Mapping) else None
        smooth = entry.get("smooth_scale") if isinstance(entry, Mapping) else None
        # Only the SOURCE-PASSTHROUGH family is passthrough-only (CLAUDE.md
        # principle 11); every other format — including real FP8_E4M3 — is
        # rendered. Read from the one table rather than a name tuple: this
        # list was ("BF16", "FP8_SOURCE") when those were the only two, and a
        # newly censused native format silently missing from it would be
        # RE-RENDERED here — emulating quantization error for bytes the
        # exporter copies verbatim, i.e. reporting a KL the artifact does not
        # have.
        skip_weight = spec.name in PASSTHROUGH_SOURCE_REQUIREMENTS
        if skip_weight and smooth is None and not _wants_act_emulation(spec):
            continue
        targets.append((qname, mod, spec, cw, smooth))
    return targets, matched


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _load_chunks(tokenizer, dataset_path, *, seqlen: int, max_tokens: int):
    """Tokenize a raw-text file into ``seqlen`` chunks (BOS-prefixed)."""
    text = Path(dataset_path).read_text(errors="ignore")
    ids = tokenizer.encode(text, add_special_tokens=False)
    ids = ids[: int(max_tokens)]
    bos = tokenizer.bos_token_id
    chunks = []
    for i in range(0, len(ids), int(seqlen)):
        block = ids[i:i + int(seqlen)]
        if not block:
            continue
        if bos is not None:
            block = [bos] + block
        chunks.append(torch.tensor(block, dtype=torch.long).unsqueeze(0))
    return chunks


# ---------------------------------------------------------------------------
# KL reduction (kl_tool.py convention, full-vocab fp32)
# ---------------------------------------------------------------------------

class _KLAccumulator:
    def __init__(self):
        self.kl_sum = 0.0
        self.kl_conf_sum = 0.0
        self.n = 0
        self.n_conf = 0
        self.agree_all = 0
        self.agree_conf = 0

    @staticmethod
    def row(teacher_lp: torch.Tensor, student_lp: torch.Tensor) -> dict:
        # teacher_lp, student_lp: [P, V] fp32 log-probs of one chunk.
        kl = forward_kl_per_token(student_lp, teacher_lp)  # [P]
        t_max_lp, t_arg = teacher_lp.max(dim=-1)
        s_arg = student_lp.argmax(dim=-1)
        conf = t_max_lp.exp() > _CONFIDENT_PROB
        agree = t_arg == s_arg
        return {"kl_sum": float(kl.sum().item()), "n": int(kl.numel()), "agree_all": int(agree.sum().item()),
                "kl_conf_sum": float(kl[conf].sum().item()), "n_conf": int(conf.sum().item()),
                "agree_conf": int((agree & conf).sum().item())}

    def add_row(self, row: Mapping):
        for name, value in row.items():
            setattr(self, name, getattr(self, name) + value)

    def add(self, teacher_lp: torch.Tensor, student_lp: torch.Tensor):
        self.add_row(self.row(teacher_lp, student_lp))

    def result(self) -> dict:
        n = max(self.n, 1)
        if self.n_conf == 0:
            # An empty confident lane has no mean: dividing by
            # max(n_conf, 1) would emit kl_confident = 0.0 — the best possible
            # score, computed over nothing — and report a win on an empty set.
            # Refuse instead; the only caller (measure_emulated_kl) already
            # carries ValueError for empty/ambiguous inputs, so fail closed
            # there too rather than emitting a number no consumer can trust.
            raise ValueError(
                "emu_forward_kl: confident lane is empty "
                f"(confident_prob_cut={_CONFIDENT_PROB!r}, "
                f"n_positions={int(self.n)}): no teacher top-1 probability "
                "strictly exceeded the cut, so kl_confident has no mean. "
                "Refusing rather than emitting 0.0 over nothing."
            )
        nc = self.n_conf
        return {
            "kl_all": self.kl_sum / n,
            "kl_confident": self.kl_conf_sum / nc,
            "top1_agreement": self.agree_conf / nc,
            "top1_agreement_all": self.agree_all / n,
            "n_positions": int(self.n),
            "n_confident": int(self.n_conf),
            # Stamp the cut that produced kl_confident/top1_agreement so any
            # consumer of the number can see which convention it came from.
            "confident_prob_cut": _CONFIDENT_PROB,
        }


def _logits(model, ids: torch.Tensor) -> torch.Tensor:
    out = model(ids)
    return out.logits if hasattr(out, "logits") else out[0]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def measure_emulated_kl(
    model_path: str,
    format_map: Mapping[str, dict],
    dataset_path: str,
    *,
    device: str = "cuda",
    seqlen: int = 512,
    max_tokens: int = 8192,
    act_emulation: bool = True,
    allow_act_fallback: bool = False,
    allow_missing_targets: bool = False,
    cache_dir: str | None = None,
    production_cache=None,
    shard: tuple[int, int] | None = None,
) -> dict:
    """Whole-model emulated forward KL-vs-BF16.

    ``shard = (index, count)`` measures one part of the fixed chunks on this replica and returns a shard record.
    ``join_emulated_kl`` builds the result from the records of all parts.

    Args:
      model_path: HF model dir / id (loaded bf16 resident).
      format_map: ``{qname: {"format": str, "col_weights": Tensor|None}}``.
        A plain ``{qname: format_str}`` is also accepted.
      dataset_path: raw-text file (held-out WikiText).
      production_cache: resident production weights for lane-owned formats.
      allow_act_fallback: a failed activation emulation silently degrades an
        arm to weight-only — a measurement confound. By default any fallback
        RAISES; pass True to tolerate it, in which case
        ``act_fallback_counts`` is reported in the result.
      allow_missing_targets: format_map entries that match no live Linear
        (e.g. a qname typo) yield a false-clean KL. By default they RAISE;
        pass True to tolerate, in which case ``n_targets_missing`` and
        ``missing_targets`` are reported in the result.
    Returns ``{kl_all, kl_confident, top1_agreement, n_positions, ...,
    confident_prob_cut, provenance{git_commit, assignment_sha256, checkpoint_sha256,
    render_sha256, activation_operations, dataset_sha256}}``. ``confident_prob_cut`` stamps the teacher top-1
    probability cut the confident lane was computed under. Raises ValueError
    when the confident lane is empty (no teacher top-1 strictly exceeded the
    cut): an empty lane has no mean, and emitting 0.0 over nothing would
    report a win on an empty set.
    """
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .replica_shards import replica, runtime_identity, shard_record, take_shard

    torch.manual_seed(0)
    dev = torch.device(device)

    tok = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=False,
        **({"cache_dir": cache_dir} if cache_dir else {}))
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=False,
        **({"cache_dir": cache_dir} if cache_dir else {}))
    checkpoint_sha256 = _checkpoint_sha256(model)
    model.to(dev).eval()

    chunks = _load_chunks(tok, dataset_path, seqlen=seqlen, max_tokens=max_tokens)
    if not chunks:
        raise ValueError("emu_forward_kl: dataset produced no token chunks")

    targets, matched = _collect_targets(model, format_map)
    missing = sorted(set(format_map) - matched)
    if missing and not allow_missing_targets:
        preview = ", ".join(missing[:20])
        raise ValueError(
            f"emu_forward_kl: {len(missing)} format_map entries matched no "
            f"live Linear (qname typo → false-clean KL): {preview}"
            + (" …" if len(missing) > 20 else "")
            + ". Pass allow_missing_targets=True to tolerate.")

    chosen = take_shard(range(len(chunks)), shard)
    swapper = _WeightSwapper(model, targets, act_emulation=act_emulation, production_cache=production_cache)
    with torch.no_grad():
        # Pass 1 — bf16 teacher log-probs, buffered fp32 on CPU.
        teacher_lp = []
        for ids in (chunks[i] for i in chosen):
            lp = torch.log_softmax(_logits(model, ids.to(dev)).float(), dim=-1)
            teacher_lp.append(lp[0].to("cpu"))

        # Pass 2 — swap weights + emulate activations, KL against the buffer.
        rows = []
        with swapper:
            for ids, t_lp in zip((chunks[i] for i in chosen), teacher_lp, strict=True):
                s_lp = torch.log_softmax(
                    _logits(model, ids.to(dev)).float(), dim=-1)[0]
                rows.append(_KLAccumulator.row(t_lp.to(dev), s_lp))

    fallbacks = {
        f"{q} [{fmt}]": n
        for (q, fmt), n in sorted(swapper.fallback_counts.items())
    }
    if fallbacks and not allow_act_fallback:
        raise RuntimeError(
            "emu_forward_kl: activation emulation failed and fell back to "
            "the unquantized input on "
            f"{len(fallbacks)} layer(s) — the arm would be measured "
            "weight-only (measurement confound): "
            + ", ".join(list(fallbacks)[:20])
            + (" …" if len(fallbacks) > 20 else "")
            + ". Pass allow_act_fallback=True to tolerate.")

    assignment = {
        q: (e["format"] if isinstance(e, Mapping) else e)
        for q, e in format_map.items()
    }
    tok_bytes = b"".join(
        c.to(torch.int32).numpy().tobytes() for c in chunks)
    counts = {"n_targets_swapped": len(targets), "n_targets_matched": len(matched)}
    provenance = {
        "git_commit": _git_commit(),
        "assignment_sha256": DIRECT_ASCII_SPACED_LAX.sha256(assignment),
        "checkpoint_sha256": checkpoint_sha256,
        "render_sha256": swapper.render_sha256,
        "activation_operations": None,  # _emulated_result sets it from all replicas, in this position.
        "dataset_sha256": _sha256(tok_bytes),
        "seqlen": int(seqlen),
        "max_tokens": int(max_tokens),
        "act_emulation": bool(act_emulation),
    }
    binding = {"chunks": len(chunks), "missing": missing, "counts": counts, "provenance": provenance}
    evidence = {"fallbacks": fallbacks, "operations": {q: sorted(ops) for q, ops in swapper.operations.items()}}
    if shard is not None:
        binding.update(positions=[int(ids.size(1)) for ids in chunks], runtime=runtime_identity(dev))
        return shard_record(binding, replica(**evidence), zip(chosen, rows, strict=True))
    return _emulated_result(binding, rows, [evidence])


def _emulated_result(binding, rows, evidence) -> dict:
    """Reduce the rows of all chunks in chunk order. ``evidence`` has one entry for each replica."""
    acc = _KLAccumulator()
    for row in rows:
        acc.add_row(row)
    result = acc.result()
    fallbacks, operations = {}, {}
    for replica in evidence:
        for name, n in replica["fallbacks"].items():
            fallbacks[name] = fallbacks.get(name, 0) + n
        for name, ops in replica["operations"].items():
            operations[name] = sorted({*operations.get(name, ()), *ops})
    if fallbacks:
        result["act_fallback_counts"] = dict(sorted(fallbacks.items()))
    if binding["missing"]:
        result["n_targets_missing"] = len(binding["missing"])
        result["missing_targets"] = binding["missing"]
    return {**result, **binding["counts"],
            "provenance": {**binding["provenance"], "activation_operations": dict(sorted(operations.items())),
                           **({"runtime": binding["runtime"]} if "runtime" in binding else {})}}


def _check_row(row, positions):
    """Require the counts and sums that ``_KLAccumulator.row`` can give for one chunk of ``positions`` tokens."""
    n, sure = row.get("n"), row.get("n_conf")
    if (row.keys() != {"kl_sum", "kl_conf_sum", "n", "n_conf", "agree_all", "agree_conf"}
            or any(type(row[k]) is not int for k in ("n", "n_conf", "agree_all", "agree_conf"))
            or any(type(row[k]) is not float or not math.isfinite(row[k]) for k in ("kl_sum", "kl_conf_sum"))
            or n != positions or not 0 <= sure <= n or not 0 <= row["agree_conf"] <= sure
            or not 0 <= row["agree_all"] - row["agree_conf"] <= n - sure or (sure == 0 and row["kl_conf_sum"] != 0)):
        raise ValueError(f"emu_forward_kl: a shard row differs from its chunk of {positions} positions")


def join_emulated_kl(records) -> dict:
    """Build the result of ``measure_emulated_kl`` from the shard records of all chunks."""
    from .replica_shards import join_shards, ordered_shards, shard_provenance

    if not records:
        raise ValueError("emu_forward_kl: no shards")
    binding = records[0]["binding"]
    chunks = range(binding["chunks"])
    rows = join_shards(chunks, binding, records)
    if not isinstance(binding.get("runtime"), dict):
        raise ValueError("emu_forward_kl: the shards name no runtime")
    for row, positions in zip(rows, binding["positions"], strict=True):
        _check_row(row, positions)
    result = _emulated_result(binding, rows, [record["replica"] for record in ordered_shards(chunks, records)])
    result["provenance"]["shards"] = shard_provenance(records)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _expand_uniform(model, fmt: str, col_weights: dict) -> dict:
    import torch.nn as nn
    fmap = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            q = canonical_linear_name(name)
            fmap[q] = {"format": fmt, "col_weights": col_weights.get(q)}
    return fmap


def _join_emu_main(argv) -> int:
    from .replica_shards import load_shard, publish_new

    ap = argparse.ArgumentParser(prog="python -m prismaquant.emu_forward_kl join")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("shards", nargs="+", metavar="PATH[@SHA256]")
    args = ap.parse_args(argv)
    text = json.dumps(join_emulated_kl([load_shard(path) for path in args.shards]), indent=2)
    publish_new(args.output, text.encode())
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["join"]:
        return _join_emu_main(argv[1:])
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    ap = argparse.ArgumentParser(
        description="Whole-model emulated forward KL-vs-BF16.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, help="raw-text held-out file")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--assignment", help="layer_config.json path")
    g.add_argument("--uniform-format", help="apply one format to all Linears")
    ap.add_argument("--col-weights-pkl", default=None,
                    help="pickle dict qname->tensor")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--no-act-emulation", action="store_true")
    ap.add_argument("--allow-act-fallback", action="store_true",
                    help="tolerate (and report) failed activation emulation "
                         "instead of raising")
    ap.add_argument("--allow-missing-targets", action="store_true",
                    help="tolerate (and report) format_map entries that "
                         "match no live Linear instead of raising")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--shard", help="Measure part INDEX/COUNT of the chunks. Write a shard to --output.")
    args = ap.parse_args(argv)
    if args.shard and not args.output:
        ap.error("--shard needs --output")

    col_weights = {}
    if args.col_weights_pkl:
        import pickle
        with open(args.col_weights_pkl, "rb") as f:
            col_weights = pickle.load(f)

    if args.uniform_format:
        # Need the model to enumerate Linears for a uniform map.
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, trust_remote_code=False)
        format_map = _expand_uniform(model, args.uniform_format, col_weights)
        del model
    else:
        from .layer_config import load_assignment
        assignment = load_assignment(args.assignment)
        format_map = {
            q: {"format": fmt, "col_weights": col_weights.get(q)}
            for q, fmt in assignment.items()
        }

    from .replica_shards import parse_shard, write_shard

    result = measure_emulated_kl(
        args.model, format_map, args.dataset,
        device=args.device, seqlen=args.seqlen, max_tokens=args.max_tokens,
        act_emulation=not args.no_act_emulation,
        allow_act_fallback=args.allow_act_fallback,
        allow_missing_targets=args.allow_missing_targets,
        cache_dir=args.cache_dir,
        shard=parse_shard(args.shard) if args.shard else None,
    )
    if args.shard:
        print(write_shard(args.output, result))
        return 0
    text = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
